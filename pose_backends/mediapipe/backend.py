"""
Isolated Google MediaPipe Pose Landmarker Backend.

This is the ONLY module in the entire repository allowed to import `mediapipe`.
Implements `skalitz.types.PoseBackend`, emitting backend-agnostic `RawPoseDetection`
instances so the Skalitz Tracking Engine has zero dependency on MediaPipe.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_backends.mediapipe.model_manager import ModelManager
from skalitz.logging_bridge import log_event, log_throttled
from skalitz.types import RawPoseDetection


def _close_detector_safely(detector: Any, label: str = "detector") -> None:
    """Closes a MediaPipe PoseLandmarker instance, reporting unexpected errors via throttled log."""
    if detector is None:
        return
    try:
        detector.close()
    except Exception as exc:
        log_throttled(f"mp_close_{label}", "WARN", "TRACKING", f"Error closing MediaPipe {label}: {exc}", interval_s=30.0)


def _shutdown_pool_safely(pool: Optional[ThreadPoolExecutor], label: str = "pool") -> None:
    """Shuts down a worker ThreadPoolExecutor cleanly, reporting unexpected errors via throttled log."""
    if pool is None:
        return
    try:
        pool.shutdown(wait=True, cancel_futures=True)
    except Exception as exc:
        log_throttled(
            f"mp_pool_{label}", "WARN", "TRACKING", f"Error shutting down MediaPipe {label}: {exc}", interval_s=30.0
        )


def _supports_cpu_num_threads() -> bool:
    try:
        import inspect

        return "cpu_num_threads" in inspect.signature(python.BaseOptions).parameters
    except (TypeError, ValueError):
        return False


# MediaPipe >= 1.4 lets one landmarker use several CPU threads (before, each call ran on one thread)
SUPPORTS_CPU_NUM_THREADS = _supports_cpu_num_threads()


def default_pose_cpu_threads(logical_cores: Optional[int] = None, cfg: Optional[Dict[str, Any]] = None) -> int:
    """
    CPU threads per MediaPipe call: 2 on CPUs with 8+ threads, else 1; `mediapipe_cpu_threads` in the
    config (1-4) overrides it. Measured on an i5-1334U (MediaPipe 1.5): 1 thread 68 ms, 2 threads 37 ms
    per pose; 2 relay workers x 2 threads gave 72 poses/s against 46 with 1 thread each.
    """
    raw = int((cfg or {}).get("mediapipe_cpu_threads", 0) or 0)
    if raw > 0:
        return max(1, min(4, raw))
    cores = int(logical_cores if logical_cores is not None else (os.cpu_count() or 4))
    return 2 if cores >= 8 else 1


def resolve_mediapipe_model_path(model_variant: str = "full", auto_download: bool = True) -> Path:
    """Resolves the bundled or cached MediaPipe Full AI `.task` model path."""
    return ModelManager.ensure_model(model_variant, auto_download=auto_download)


DEFAULT_MODEL_PATH = ModelManager.locate_model("full") or ModelManager.get_cached_model_path("full")


class MediaPipePoseBackend:
    """
    Wraps `mediapipe.tasks.python.vision.PoseLandmarker` in VIDEO running mode,
    translating MediaPipe results into neutral `RawPoseDetection` objects.
    """

    name: str = "mediapipe"

    def __init__(
        self,
        model_path: Optional[Path] = None,
        model_variant: Optional[str] = None,
        max_players: int = 1,
        detection_confidence: float = 0.50,
        use_segmentation: bool = True,
        infer_quality_mode: str = "auto",
        segmentation_mode: str = "accurate",
        gpu_acceleration_enabled: bool = False,
        gpu_accelerator: Any = None,
        use_lite_model: bool = False,
        low_fps_tracking: bool = False,
        cpu_threads: int = 1,
        background_warmup: bool = False,
    ) -> None:
        self.model_variant = ModelManager.normalize_variant(model_variant or "full")
        # 1P on a slow PC: keep following the dancer from the previous frame instead of dropping
        # the pose and searching the whole picture again (see `set_low_fps_tracking`)
        self.low_fps_tracking = bool(low_fps_tracking)
        self.cpu_threads = max(1, min(4, int(cpu_threads or 1)))
        self.use_lite_model = bool(use_lite_model)
        if model_path:
            self.model_path = Path(model_path)
        elif self.use_lite_model:
            lite_path = ModelManager.resolve_optional_lite_crop_model()
            if lite_path is not None and lite_path.is_file():
                self.model_path = lite_path
                self.model_variant = "lite"
            else:
                self.model_path = resolve_mediapipe_model_path(self.model_variant)
        else:
            self.model_path = resolve_mediapipe_model_path(self.model_variant)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo do MediaPipe não encontrado: {self.model_path}")

        self.max_players = max(1, min(4, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self.gpu_acceleration_enabled = bool(gpu_acceleration_enabled)
        self._gpu_accelerator = gpu_accelerator
        self.detector: Optional[Any] = None
        self._main_last_ts: int = 0
        self._slot_detectors: List[Any] = []
        self._slot_pool: Optional[ThreadPoolExecutor] = None
        self._slot_last_ts: List[int] = [0] * self.max_players
        self._slot_crop_bufs: List[Optional[np.ndarray]] = [None] * self.max_players
        self._slot_resize_bufs: List[Optional[np.ndarray]] = [None] * self.max_players
        self._slot_model_variant: str = "full"
        self.supports_bgr_crops: bool = True
        # 2P with both dancers, pipelined: lane 0 is the slot detectors above, lanes 1.. are extra
        # per-slot detector sets, so consecutive frames infer side by side like the 1P relay.
        # Each entry: (detectors, pool, last_ts, crop_bufs, resize_bufs).
        self._extra_crop_lanes: List[Tuple[List[Any], ThreadPoolExecutor, List[int], list, list]] = []
        self._relay_detectors: List[Any] = []
        self._relay_pools: List[ThreadPoolExecutor] = []
        self._relay_last_ts: List[int] = [0, 0]
        self._relay_next_idx: int = 0
        self._relay_thread_init: Optional[Callable[[int], None]] = None
        self.relay_worker_count: int = 2
        # 2P with one dancer: a num_poses=2 landmarker on its own thread looks for the second dancer
        # a few times a second while the relay workers follow the first one
        self._probe_detector: Any = None
        self._probe_pool: Optional[ThreadPoolExecutor] = None
        self._probe_last_ts: int = 0
        self._det_c: float = 0.50
        self._pres_c: float = 0.50
        self._track_c: float = 0.50
        # Building a landmarker takes 0.4-0.9 s (1.6 s for the four 4P crop detectors). Built on the pose
        # thread, the first crop, relay job or probe froze tracking for that long, which is how dancers got
        # dropped right after a second pose showed up. With `background_warmup` they are built on a helper
        # thread while tracking goes on through the paths already open (see `_warm`).
        self.background_warmup = bool(background_warmup)
        self._warm_lock = threading.Lock()
        self._warm_threads: Dict[str, threading.Thread] = {}
        self._warm_thread_gen: Dict[str, int] = {}  # generation each `_warm_threads` entry builds for
        self._warm_stale_threads: List[threading.Thread] = []  # cancelled builds replaced while running
        self._warm_gen: Dict[str, int] = {}
        self._warm_retry_at: Dict[str, float] = {}
        # Landmarkers replaced while the pose thread may still be inside one; closed on that thread
        self._retired_detectors: List[Any] = []
        self._init_detector()
        if self.background_warmup and self.max_players >= 2:
            self._prewarm_multi()

    WARM_RETRY_S = 10.0

    def _warm(
        self,
        key: str,
        build: Callable[[], Any],
        install: Callable[[Any], None],
        discard: Callable[[Any], None],
    ) -> None:
        """Builds `key` on a daemon thread unless a build is running or a failed one is cooling down.

        `install` runs under `_warm_lock` only if no `_cancel_warm(key)` happened since the start;
        otherwise the result goes to `discard`. A failed build is retried after WARM_RETRY_S.
        A build still running for a cancelled generation (e.g. the config `reconfigure()` replaced) does
        not hold back the new one: both run, and the stale one discards its result.
        """
        with self._warm_lock:
            gen = self._warm_gen.get(key, 0)
            running = self._warm_threads.get(key)
            if running is not None and running.is_alive():
                if self._warm_thread_gen.get(key) == gen:
                    return
                # still joined by wait_warm(); finished ones are dropped here, since the app never calls it
                self._warm_stale_threads = [th for th in self._warm_stale_threads if th.is_alive()]
                self._warm_stale_threads.append(running)
            if time.monotonic() < self._warm_retry_at.get(key, 0.0):
                return

            def _run() -> None:
                t0 = time.perf_counter()
                try:
                    built = build()
                except Exception as exc:
                    with self._warm_lock:
                        if self._warm_gen.get(key, 0) == gen:
                            self._warm_retry_at[key] = time.monotonic() + self.WARM_RETRY_S
                    log_event("WARN", "TRACKING", f"Background MediaPipe build '{key}' failed: {exc}")
                    return
                with self._warm_lock:
                    current = self._warm_gen.get(key, 0) == gen
                    if current:
                        install(built)
                if not current:
                    discard(built)
                    return
                log_event(
                    "INFO", "TRACKING",
                    f"MediaPipe '{key}' built in the background in {time.perf_counter() - t0:.2f}s (tracking kept running).",
                )

            th = threading.Thread(target=_run, name=f"MPWarm-{key}", daemon=True)
            self._warm_threads[key] = th
            self._warm_thread_gen[key] = gen
        th.start()

    def _cancel_warm(self, *keys: str) -> None:
        with self._warm_lock:
            for key in keys:
                self._warm_gen[key] = self._warm_gen.get(key, 0) + 1
                self._warm_retry_at.pop(key, None)

    def wait_warm(self, timeout: float = 30.0) -> None:
        """Waits for the background builds in flight (tests and shutdown)."""
        deadline = time.monotonic() + timeout
        with self._warm_lock:
            threads = list(self._warm_stale_threads) + list(self._warm_threads.values())
        for th in threads:
            th.join(max(0.0, deadline - time.monotonic()))
        with self._warm_lock:
            self._warm_stale_threads = [th for th in self._warm_stale_threads if th.is_alive()]

    def _prewarm_multi(self) -> None:
        """2P-4P: builds the crop detectors and the second-dancer probe before the first time they are needed."""
        self._slots_available()
        self._probe_available()

    def _close_retired(self) -> None:
        retired = getattr(self, "_retired_detectors", None) or []
        while retired:
            _close_detector_safely(retired.pop(), "retired_detector")

    def _create_single_landmarker(
        self,
        *,
        num_poses: int,
        det_c: float,
        pres_c: float,
        track_c: float,
        use_neural_seg: bool,
        allow_gpu_probe: bool = True,
        model_path_override: Optional[Path] = None,
    ) -> Tuple[Any, str]:
        eff_model_path = Path(model_path_override) if model_path_override is not None else self.model_path
        delegate_label = "CPU"
        detector = None
        if allow_gpu_probe and self.gpu_acceleration_enabled and hasattr(python.BaseOptions, "Delegate"):
            try:
                gpu_base = python.BaseOptions(
                    model_asset_path=str(eff_model_path),
                    delegate=python.BaseOptions.Delegate.GPU,
                )
                gpu_opts = vision.PoseLandmarkerOptions(
                    base_options=gpu_base,
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=num_poses,
                    min_pose_detection_confidence=det_c,
                    min_pose_presence_confidence=pres_c,
                    min_tracking_confidence=track_c,
                    output_segmentation_masks=use_neural_seg,
                )
                detector = vision.PoseLandmarker.create_from_options(gpu_opts)
                delegate_label = "GPU"
                if self._gpu_accelerator is not None:
                    self._gpu_accelerator.record_mediapipe_probe(True, "MediaPipe GPU delegate active")
            except Exception as exc:
                first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)
                reason = f"{type(exc).__name__}: {first_line[:160]}"
                if self._gpu_accelerator is not None:
                    self._gpu_accelerator.record_mediapipe_probe(False, reason)
                log_event(
                    "INFO",
                    "GPU",
                    f"MediaPipe GPU delegate unavailable; falling back cleanly to CPU (XNNPACK): {reason}",
                )
                detector = None

        if detector is None:
            base_kwargs: Dict[str, Any] = {"model_asset_path": str(eff_model_path)}
            if SUPPORTS_CPU_NUM_THREADS and getattr(self, "cpu_threads", 1) > 1:
                base_kwargs["cpu_num_threads"] = int(self.cpu_threads)
            base_options = python.BaseOptions(**base_kwargs)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=num_poses,
                min_pose_detection_confidence=det_c,
                min_pose_presence_confidence=pres_c,
                min_tracking_confidence=track_c,
                output_segmentation_masks=use_neural_seg,
            )
            detector = vision.PoseLandmarker.create_from_options(options)
        return detector, delegate_label

    def _main_detector_params(self, low_fps_tracking: bool) -> Tuple[float, float, float, int, bool]:
        """(det_c, pres_c, track_c, num_poses, use_neural_seg) of the main full-frame landmarker."""
        if self.max_players >= 2:
            det_c = max(0.35, min(0.55, float(self.detection_confidence) * 0.85))
            pres_c = max(0.25, min(0.45, det_c * 0.72))
            track_c = max(0.20, min(0.38, det_c * 0.58))
            # Use exact num_poses=max_players so MediaPipe disables pose_detector.tflite
            # as soon as all active dancers are locked.
            detector_num_poses = self.max_players
        else:
            det_c = max(0.50, min(0.72, float(self.detection_confidence)))
            pres_c = max(0.50, min(0.68, det_c))
            # Keep pose tracking sticky through fast floor drops & rolls while keeping
            # fresh-person detection (det_c) and presence (pres_c) strict against empty-room noise.
            track_c = max(0.38, min(0.52, det_c * 0.76))
            if low_fps_tracking:
                # At ~5-15 poses/s the body moves a lot between frames, so the region MediaPipe carries
                # over from the previous frame lags behind it and the pose's presence score dips. With the
                # usual 0.50 the pose is dropped and the next frame has to find the dancer from scratch
                # (pose_detector over the whole picture), which is what fails. Finding a new person keeps
                # the normal detection threshold; only an already followed pose is kept alive longer.
                pres_c = 0.38
                track_c = 0.30
            detector_num_poses = 1
        # The whole-picture search always asks for the neural silhouette: it comes out of the same landmark
        # network, so it costs nothing measurable (4P search, one dancer: 41 ms with it, 44 ms without). In
        # 3P/4P this search is what runs while a lone dancer is being lost or found again (on the floor, for
        # instance); without it their silhouette flipped to the anatomical one at exactly those moments. With
        # 3+ dancers tracked the silhouette is anatomical anyway (`SkalitzTracker._effective_segmentation_mode`).
        use_neural_seg = bool(self.use_segmentation)
        return det_c, pres_c, track_c, detector_num_poses, use_neural_seg

    def _build_main_detector(self, low_fps_tracking: bool) -> Tuple[Tuple[float, float, float, int, bool], Any, str]:
        params = self._main_detector_params(low_fps_tracking)
        det_c, pres_c, track_c, num_poses, use_neural_seg = params
        detector, delegate_label = self._create_single_landmarker(
            num_poses=num_poses,
            det_c=det_c,
            pres_c=pres_c,
            track_c=track_c,
            use_neural_seg=use_neural_seg,
            allow_gpu_probe=True,
        )
        return params, detector, delegate_label

    def _install_main_detector(self, built: Tuple[Tuple[float, float, float, int, bool], Any, str]) -> None:
        params, detector, delegate_label = built
        det_c, pres_c, track_c, num_poses, _seg = params
        old = self.detector
        self._det_c = det_c
        self._pres_c = pres_c
        self._track_c = track_c
        self.detector = detector
        # `_main_last_ts` is not reset: this may run on an MPWarm thread while the pose thread is between
        # taking a timestamp and inferring in `detect_video`, and a reset there let the next frame repeat
        # that timestamp on the new landmarker (VIDEO mode raises). Any start value suits a new landmarker.
        if old is not None and old is not detector:
            self._retired_detectors.append(old)
        print(
            f"[TRACKER] MediaPipe Pose Landmarker ({self.model_variant}, {delegate_label}) initialized "
            f"(model={self.model_path.name}, num_poses={num_poses}, det={det_c:.2f}, "
            f"pres={pres_c:.2f}, track={track_c:.2f}, infer={self.infer_quality_mode}, "
            f"seg={self.segmentation_mode}, low_fps_tracking={self.low_fps_tracking}, "
            f"cpu_threads={self.cpu_threads if SUPPORTS_CPU_NUM_THREADS else 1})."
        )

    def _init_detector(self) -> None:
        self._install_main_detector(self._build_main_detector(self.low_fps_tracking))
        self._close_retired()

    def set_low_fps_tracking(self, enabled: bool) -> bool:
        """Switches the 1P landmarker's thresholds for a low pose rate; returns True if it was rebuilt.

        Only the main full-frame landmarker is recreated (its VIDEO state restarts, as after a lost
        pose); the 2P/4P crop slots and the 1P relay workers keep running untouched. With
        `background_warmup` the new one is built on a helper thread and the old one keeps working until
        it is ready: the switch happens when the pose rate is already low, so a pause there costs the most.
        """
        enabled = bool(enabled)
        if enabled == self.low_fps_tracking:
            return False
        if self.max_players != 1 or self.detector is None:
            self.low_fps_tracking = enabled
            return False
        if self.background_warmup:
            running = self._warm_threads.get("main")
            if running is not None and running.is_alive():
                return False  # the previous switch is still being built; asked again later
            self.low_fps_tracking = enabled
            self._warm(
                "main",
                lambda: self._build_main_detector(enabled),
                self._install_main_detector,
                lambda built: built[1].close(),
            )
            return True
        self.low_fps_tracking = enabled
        old = self.detector
        self.detector = None
        _close_detector_safely(old, "main_low_fps_swap")
        self._init_detector()
        return True

    def _crop_thresholds(self) -> Tuple[float, float, float]:
        """(det_c, pres_c, track_c) of every per-player crop landmarker: the slot detectors and all 2P lanes.

        Pipelined 2P sends a dancer's consecutive frames to lane 0 and lanes 1.. in turn, so they share one
        set of thresholds.
        """
        det_c = max(0.42, min(0.65, float(self.detection_confidence)))
        # Match full-frame multi-player continuity so 2P-4P crops hold floor moves equally well.
        pres_c = max(0.28, min(0.45, det_c * 0.72))
        track_c = max(0.22, min(0.38, det_c * 0.58))
        return det_c, pres_c, track_c

    def _build_slot_detectors(self, n_slots: int) -> Tuple[List[Any], ThreadPoolExecutor, str]:
        det_c, pres_c, track_c = self._crop_thresholds()
        crop_model_path = (
            ModelManager.resolve_optional_lite_crop_model()
            if n_slots >= 3
            else None
        )
        variant = "lite" if crop_model_path is not None else "full"
        dets: List[Any] = []
        try:
            for _ in range(n_slots):
                d, _ = self._create_single_landmarker(
                    num_poses=1,
                    det_c=det_c,
                    pres_c=pres_c,
                    track_c=track_c,
                    use_neural_seg=bool(self.use_segmentation) and n_slots < 3,
                    allow_gpu_probe=False,
                    model_path_override=crop_model_path,
                )
                dets.append(d)
        except Exception:
            self._discard_detectors(dets)
            raise
        return dets, ThreadPoolExecutor(max_workers=2, thread_name_prefix="MPMultiSlot"), variant

    @staticmethod
    def _discard_detectors(dets: List[Any], pool: Optional[ThreadPoolExecutor] = None) -> None:
        _shutdown_pool_safely(pool, "discard_slot_pool")
        for d in dets:
            _close_detector_safely(d, "discard_slot_detector")

    def _install_slot_detectors(self, built: Tuple[List[Any], ThreadPoolExecutor, str]) -> None:
        dets, pool, variant = built
        n_slots = len(dets)
        self._slot_model_variant = variant
        self._slot_last_ts = [0] * n_slots
        self._slot_crop_bufs = [None] * n_slots
        self._slot_resize_bufs = [None] * n_slots
        self._slot_pool = pool
        self._slot_detectors = dets  # last: readiness is judged on the detectors
        log_event(
            "INFO",
            "TRACKING_MULTI",
            f"Parallel {n_slots}P MediaPipe crop workers initialized "
            f"({n_slots}x num_poses=1 on 2-worker pool, model={variant}).",
        )

    def _slots_ready(self) -> bool:
        return len(self._slot_detectors) == self.max_players and self._slot_pool is not None

    def _slots_available(self) -> bool:
        """True when the crop detectors can run now; with `background_warmup` never builds on this thread."""
        if not self.background_warmup:
            return self._ensure_slot_detectors()
        if self._slots_ready():
            return True
        n_slots = self.max_players
        if n_slots >= 2:
            self._warm(
                "slots",
                lambda: self._build_slot_detectors(n_slots),
                self._install_slot_detectors,
                lambda built: self._discard_detectors(built[0], built[1]),
            )
        return False

    def crops_ready(self) -> bool:
        """True when the per-player crop detectors can run now (starts building them if needed)."""
        return self.max_players >= 2 and self._slots_available()

    def _ensure_slot_detectors(self) -> bool:
        """
        Lazily initializes `max_players` independent num_poses=1 detectors (one per slot so each
        dancer keeps isolated RunningMode.VIDEO tracking state) backed by a 2-worker ThreadPoolExecutor
        (caps concurrent XNNPACK pools at 2 to prevent L2/L3 cache thrashing in 3P/4P).
        In 3P/4P, automatically uses the bundled `pose_landmarker_lite.task` when available.
        Builds on the calling thread; the hot paths use `_slots_available`.
        """
        n_slots = self.max_players
        if self._slots_ready():
            return True
        if n_slots < 2:
            return False
        if self._slot_detectors:
            self._close_slot_detectors()
        try:
            self._install_slot_detectors(self._build_slot_detectors(n_slots))
            return True
        except Exception as exc:
            self._close_slot_detectors()
            log_event("WARN", "TRACKING_MULTI", f"Parallel {n_slots}P worker init failed; using full-frame: {exc}")
            return False

    def _close_slot_detectors(self) -> None:
        self._close_extra_crop_lanes()
        if self._slot_pool is not None:
            _shutdown_pool_safely(self._slot_pool, "slot_pool")
            self._slot_pool = None
        for d in self._slot_detectors:
            _close_detector_safely(d, "slot_detector")
        self._slot_detectors = []
        self._slot_last_ts = [0, 0]

    def set_relay_thread_init(self, callback: Optional[Callable[[int], None]]) -> None:
        """Registers an optional thread-initializer `cb(worker_idx)` for 1P relay worker threads."""
        self._relay_thread_init = callback

    def set_relay_worker_count(self, count: int) -> None:
        """Sets how many relay workers run side by side (2-4); takes effect before the first relay job."""
        count = max(2, min(4, int(count)))
        if count != self.relay_worker_count:
            self._cancel_warm("relay")
            if self._relay_detectors:
                self._close_relay_detectors()
        self.relay_worker_count = count

    def _build_relay_detectors(self, n: int) -> Tuple[List[Any], List[ThreadPoolExecutor]]:
        dets: List[Any] = []
        pools: List[ThreadPoolExecutor] = []
        try:
            for idx in range(n):
                d, _ = self._create_single_landmarker(
                    num_poses=1,
                    det_c=self._det_c,
                    pres_c=self._pres_c,
                    track_c=self._track_c,
                    use_neural_seg=bool(self.use_segmentation),
                    allow_gpu_probe=False,
                )
                dets.append(d)
                init_cb = self._relay_thread_init
                if init_cb is not None:
                    pool = ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=f"MP1PRelay{idx}",
                        initializer=init_cb,
                        initargs=(idx,),
                    )
                else:
                    pool = ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=f"MP1PRelay{idx}",
                    )
                pools.append(pool)
        except Exception:
            for pool in pools:
                pool.shutdown(wait=False)
            self._discard_detectors(dets)
            raise
        return dets, pools

    def _discard_relay_build(self, built: Tuple[List[Any], List[ThreadPoolExecutor]]) -> None:
        dets, pools = built
        for pool in pools:
            _shutdown_pool_safely(pool, "discard_relay_pool")
        self._discard_detectors(dets)

    def _install_relay_detectors(self, built: Tuple[List[Any], List[ThreadPoolExecutor]]) -> None:
        dets, pools = built
        n = len(dets)
        self._relay_last_ts = [0] * n
        self._relay_next_idx = 0
        self._relay_pools = pools
        self._relay_detectors = dets  # last: readiness is judged on the detectors
        log_event(
            "INFO",
            "TRACKING_1P",
            f"{n}-Worker Pipelined MediaPipe Relay initialized ({n}x num_poses=1 workers, max_players={self.max_players}).",
        )

    def _relay_ready(self) -> bool:
        n = self.relay_worker_count
        return len(self._relay_detectors) == n and len(self._relay_pools) == n

    def _ensure_relay_detectors(self) -> bool:
        """
        Lazily initializes `relay_worker_count` independent `num_poses=1` MediaPipe PoseLandmarkers,
        each pinned to its own single-thread executor (`MP1PRelay0..3`), so 60 FPS cameras can
        pipeline consecutive frames in parallel while preserving strict per-worker monotonic
        timestamps and XNNPACK thread-local cache affinity. One MediaPipe call uses little of a
        multi-core CPU, so N workers give close to N times the poses per second (measured on an
        i5-1334U: 1/2/3/4 workers -> 14/27/41/53 poses/s, each pose 68-73 ms).
        Used by 1P, and by 2P while only one dancer is in view. With `background_warmup` they are built
        on a helper thread and this returns False (the caller infers synchronously) until they are ready.
        """
        if self._relay_ready():
            return True
        n = self.relay_worker_count
        if self.background_warmup:
            self._warm(
                "relay",
                lambda: self._build_relay_detectors(n),
                self._install_relay_detectors,
                self._discard_relay_build,
            )
            return False
        try:
            self._install_relay_detectors(self._build_relay_detectors(n))
            return True
        except Exception as exc:
            self._close_relay_detectors()
            log_event("WARN", "TRACKING_1P", f"1P Relay worker init failed; using single-worker path: {exc}")
            return False

    def _close_relay_detectors(self) -> None:
        for pool in self._relay_pools:
            _shutdown_pool_safely(pool, "relay_pool")
        self._relay_pools = []
        for d in self._relay_detectors:
            _close_detector_safely(d, "relay_detector")
        self._relay_detectors = []
        self._relay_last_ts = [0] * max(2, int(getattr(self, "relay_worker_count", 2)))
        self._relay_next_idx = 0

    def submit_video_relay(
        self,
        image_rgb: np.ndarray,
        timestamp_ms: int,
    ) -> Optional[Future]:
        """
        Submits a contiguous RGB frame to the next alternating 1P Relay worker (A or B).
        Returns a `Future` resolving to `(List[RawPoseDetection], infer_ms)`, or `None` if
        relay is unavailable (caller should fall back to synchronous `detect_video`).
        """
        if not self._ensure_relay_detectors():
            return None
        w_idx = self._relay_next_idx
        self._relay_next_idx = (w_idx + 1) % len(self._relay_detectors)
        ts = max(int(timestamp_ms), self._relay_last_ts[w_idx] + 1)
        self._relay_last_ts[w_idx] = ts
        det = self._relay_detectors[w_idx]
        pool = self._relay_pools[w_idx]

        def _run_relay(img: np.ndarray, ts_val: int) -> Tuple[List[RawPoseDetection], float]:
            t0 = time.perf_counter()
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
            res = det.detect_for_video(mp_img, ts_val)
            dets = self._extract_detections(res)
            return dets, (time.perf_counter() - t0) * 1000.0

        return pool.submit(_run_relay, image_rgb, ts)

    def _build_probe(self) -> Tuple[Any, ThreadPoolExecutor]:
        det, _ = self._create_single_landmarker(
            num_poses=1,
            det_c=self._det_c,
            pres_c=self._pres_c,
            track_c=self._track_c,
            use_neural_seg=False,
            allow_gpu_probe=False,
        )
        init_cb = self._relay_thread_init
        kwargs: Dict[str, Any] = {"max_workers": 1, "thread_name_prefix": "MP2PProbe"}
        if init_cb is not None:
            # The worker index after the relay workers (they may not be built yet)
            kwargs.update(initializer=init_cb, initargs=(int(self.relay_worker_count),))
        return det, ThreadPoolExecutor(**kwargs)

    def _install_probe(self, built: Tuple[Any, ThreadPoolExecutor]) -> None:
        det, pool = built
        self._probe_pool = pool
        self._probe_detector = det  # last: readiness is judged on the detector

    def _probe_available(self) -> bool:
        if self.max_players < 2:
            return False
        if self._probe_detector is not None and self._probe_pool is not None:
            return True
        if self.background_warmup:
            self._warm(
                "probe",
                self._build_probe,
                self._install_probe,
                lambda built: self._discard_detectors([built[0]], built[1]),
            )
            return False
        try:
            self._install_probe(self._build_probe())
            return True
        except Exception as exc:
            self._close_probe()
            log_event("WARN", "TRACKING_2P", f"Second-player probe unavailable: {exc}")
            return False

    def submit_second_player_probe(self, image_rgb: np.ndarray, timestamp_ms: int) -> Optional[Future]:
        """
        Runs the 2P second-dancer search once, on its own thread, over a full RGB frame the caller
        no longer touches (the tracker paints the dancer it already follows grey, so one pose is
        enough). Returns a `Future` resolving to `List[RawPoseDetection]`, or `None` if this is not
        a 2P backend or the probe cannot start (or, with `background_warmup`, is still being built).
        """
        if not self._probe_available():
            return None
        ts = max(int(timestamp_ms), self._probe_last_ts + 1)
        self._probe_last_ts = ts
        det = self._probe_detector

        def _run_probe(img: np.ndarray, ts_val: int) -> List[RawPoseDetection]:
            return self._extract_detections(
                det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), ts_val)
            )

        assert self._probe_pool is not None
        return self._probe_pool.submit(_run_probe, image_rgb, ts)

    def _close_probe(self) -> None:
        if getattr(self, "_probe_pool", None) is not None:
            _shutdown_pool_safely(self._probe_pool, "probe_pool")
        self._probe_pool = None
        if getattr(self, "_probe_detector", None) is not None:
            _close_detector_safely(self._probe_detector, "probe_detector")
        self._probe_detector = None
        self._probe_last_ts = 0

    @staticmethod
    def _extract_detections(result: Any) -> List[RawPoseDetection]:
        world_list = list(result.pose_world_landmarks) if getattr(result, "pose_world_landmarks", None) else []
        norm_list = list(result.pose_landmarks) if getattr(result, "pose_landmarks", None) else []
        seg_list = list(result.segmentation_masks) if getattr(result, "segmentation_masks", None) else []

        count = min(len(world_list), len(norm_list))
        detections: List[RawPoseDetection] = []
        for idx in range(count):
            w_lm = world_list[idx]
            n_lm = norm_list[idx]
            if w_lm and n_lm:
                seg_obj = seg_list[idx] if idx < len(seg_list) else None
                detections.append(
                    RawPoseDetection(
                        world_landmarks=w_lm,
                        norm_landmarks=n_lm,
                        segmentation_mask=seg_obj,
                    )
                )
        return detections

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        if getattr(self, "_retired_detectors", None):
            self._close_retired()  # a landmarker swapped in the background; this thread is done with it
        if self.detector is None:
            return []
        ts = max(int(timestamp_ms), self._main_last_ts + 1)
        self._main_last_ts = ts
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self.detector.detect_for_video(mp_image, ts)
        return self._extract_detections(result)

    @staticmethod
    def _ensure_slot_buf(
        pool: List[Optional[np.ndarray]],
        idx: int,
        shape: Tuple[int, ...],
    ) -> np.ndarray:
        while len(pool) <= idx:
            pool.append(None)
        buf = pool[idx]
        if buf is None or buf.shape != shape or buf.dtype != np.uint8:
            buf = np.empty(shape, dtype=np.uint8)
            pool[idx] = buf
        return buf

    def detect_video_crops(
        self,
        image_rgb: np.ndarray,
        timestamp_ms: int,
        crop_boxes: List[Tuple[float, float, float, float]],
        *,
        max_crop_w: int = 256,
        src_is_bgr: bool = False,
        slot_indices: Optional[List[int]] = None,
    ) -> List[Tuple[Optional[RawPoseDetection], Tuple[float, float, float, float]]]:
        """
        Executes independent `num_poses=1` MediaPipe PoseLandmarkers concurrently (capped at
        2 active threads) on per-player normalized ROI crops `(rx0, ry0, rx1, ry1)`.
        When `slot_indices` is supplied (e.g. `[0, 1]` or `[2, 3]` for 4P Checkerboard 2+2),
        each crop runs on its own persistent slot detector & buffer so temporal VIDEO state
        is never corrupted across players.
        Returns `[(detection_or_None, snapped_norm_box), ...]` aligned with `crop_boxes`.
        """
        n_crops = len(crop_boxes)
        if n_crops == 0 or n_crops > self.max_players or image_rgb is None or image_rgb.ndim != 3:
            return []
        if not self._slots_available() or self._slot_pool is None:
            return []

        if slot_indices is None:
            eff_indices = list(range(n_crops))
        else:
            if len(slot_indices) != n_crops:
                return []
            eff_indices = [int(i) for i in slot_indices]
            if any(i < 0 or i >= len(self._slot_detectors) for i in eff_indices):
                return []

        ih, iw = image_rgb.shape[:2]
        if iw < 32 or ih < 32:
            return []

        jobs = self._cut_crops(
            image_rgb, timestamp_ms, crop_boxes, eff_indices, self._slot_last_ts,
            self._slot_crop_bufs, self._slot_resize_bufs, max_crop_w, src_is_bgr,
        )
        dets = self._slot_detectors

        def _run_slot(slot_idx: int, crop_img: np.ndarray, ts: int) -> Optional[RawPoseDetection]:
            return self._detect_one_crop(dets[slot_idx], crop_img, ts)

        futs = [
            (self._slot_pool.submit(_run_slot, s_idx, c_img, ts), snapped)
            for s_idx, c_img, ts, snapped in jobs
        ]
        return self._collect_crop_results(futs)

    def _cut_crops(
        self,
        image_rgb: np.ndarray,
        timestamp_ms: int,
        crop_boxes: List[Tuple[float, float, float, float]],
        eff_indices: List[int],
        last_ts: List[int],
        crop_bufs: List[Optional[np.ndarray]],
        resize_bufs: List[Optional[np.ndarray]],
        max_crop_w: int,
        src_is_bgr: bool,
    ) -> List[Tuple[int, np.ndarray, int, Tuple[float, float, float, float]]]:
        """Cuts, resizes and converts each crop into that slot's own buffer: `(slot, crop, ts, snapped_box)`."""
        jobs = []
        for slot_idx, box in zip(eff_indices, crop_boxes, strict=False):
            crop_in, snapped = self._cut_one_crop(
                image_rgb, box, slot_idx, crop_bufs, resize_bufs, max_crop_w, src_is_bgr
            )
            jobs.append((slot_idx, crop_in, self._next_slot_ts(last_ts, slot_idx, timestamp_ms), snapped))
        return jobs

    @staticmethod
    def _next_slot_ts(last_ts: List[int], slot_idx: int, timestamp_ms: int) -> int:
        ts = max(int(timestamp_ms), last_ts[slot_idx] + 1)
        last_ts[slot_idx] = ts
        return ts

    @staticmethod
    def _snap_crop_box(
        box: Tuple[float, float, float, float], iw: int, ih: int
    ) -> Tuple[Tuple[int, int, int, int], Tuple[float, float, float, float]]:
        rx0, ry0, rx1, ry1 = box
        px0 = max(0, min(iw - 8, int(round(rx0 * iw))))
        py0 = max(0, min(ih - 8, int(round(ry0 * ih))))
        px1 = max(px0 + 8, min(iw, int(round(rx1 * iw))))
        py1 = max(py0 + 8, min(ih, int(round(ry1 * ih))))
        return (px0, py0, px1, py1), (px0 / float(iw), py0 / float(ih), px1 / float(iw), py1 / float(ih))

    crop_gamma_lut: Optional[np.ndarray] = None  # dark-room curve for crops of the raw picture, set by the tracker

    def _cut_one_crop(
        self,
        image_rgb: np.ndarray,
        box: Tuple[float, float, float, float],
        slot_idx: int,
        crop_bufs: List[Optional[np.ndarray]],
        resize_bufs: List[Optional[np.ndarray]],
        max_crop_w: int,
        src_is_bgr: bool,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        ih, iw = image_rgb.shape[:2]
        (px0, py0, px1, py1), snapped = self._snap_crop_box(box, iw, ih)
        crop = image_rgb[py0:py1, px0:px1]
        cw = px1 - px0
        ch = py1 - py0
        if cw > max_crop_w > 0:
            nw = max_crop_w
            nh = max(32, (int(round(ch * (max_crop_w / float(cw)))) // 2) * 2)
            interp = cv2.INTER_LINEAR if (cw / float(nw)) < 1.5 else cv2.INTER_AREA
            if src_is_bgr:
                tmp_buf = self._ensure_slot_buf(resize_bufs, slot_idx, (nh, nw, 3))
                cv2.resize(crop, (nw, nh), dst=tmp_buf, interpolation=interp)
                crop_in = self._ensure_slot_buf(crop_bufs, slot_idx, (nh, nw, 3))
                cv2.cvtColor(tmp_buf, cv2.COLOR_BGR2RGB, dst=crop_in)
            else:
                crop_in = self._ensure_slot_buf(crop_bufs, slot_idx, (nh, nw, 3))
                cv2.resize(crop, (nw, nh), dst=crop_in, interpolation=interp)
        elif src_is_bgr:
            crop_in = self._ensure_slot_buf(crop_bufs, slot_idx, (ch, cw, 3))
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB, dst=crop_in)
        elif crop.flags["C_CONTIGUOUS"]:
            crop_in = crop
        else:
            crop_in = self._ensure_slot_buf(crop_bufs, slot_idx, (ch, cw, 3))
            np.copyto(crop_in, crop)
        lut = self.crop_gamma_lut
        if src_is_bgr and lut is not None:
            cv2.LUT(crop_in, lut, dst=crop_in)
        return crop_in, snapped

    def _detect_one_crop(self, det: Any, crop_img: np.ndarray, ts: int) -> Optional[RawPoseDetection]:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_img)
        res = det.detect_for_video(mp_img, ts)
        dets = self._extract_detections(res)
        return dets[0] if dets else None

    @staticmethod
    def _collect_crop_results(
        futs: List[Tuple[Future, Tuple[float, float, float, float]]],
    ) -> List[Tuple[Optional[RawPoseDetection], Tuple[float, float, float, float]]]:
        out: List[Tuple[Optional[RawPoseDetection], Tuple[float, float, float, float]]] = []
        for fut, snapped in futs:
            try:
                out.append((fut.result(), snapped))
            except Exception as exc:
                log_throttled("mp_crop_err", "WARN", "TRACKING_2P", f"MediaPipe 2P crop inference error: {exc}", interval_s=5.0)
                out.append((None, snapped))
        return out

    def _build_crop_lanes(self, n_extra: int) -> List[Tuple[List[Any], ThreadPoolExecutor, List[int], list, list]]:
        det_c, pres_c, track_c = self._crop_thresholds()
        built: List[Tuple[List[Any], ThreadPoolExecutor, List[int], list, list]] = []
        try:
            for lane in range(1, n_extra + 1):
                dets: List[Any] = []
                try:
                    for _ in range(2):
                        d, _ = self._create_single_landmarker(
                            num_poses=1, det_c=det_c, pres_c=pres_c, track_c=track_c,
                            use_neural_seg=bool(self.use_segmentation), allow_gpu_probe=False,
                        )
                        dets.append(d)
                except Exception:
                    self._discard_detectors(dets)
                    raise
                pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"MP2PLane{lane}")
                built.append((dets, pool, [0, 0], [None, None], [None, None]))
        except Exception:
            self._discard_crop_lanes(built)
            raise
        return built

    def _discard_crop_lanes(self, built: List[Tuple[List[Any], ThreadPoolExecutor, List[int], list, list]]) -> None:
        for dets, pool, _ts, _cb, _rb in built:
            self._discard_detectors(dets, pool)

    def _install_crop_lanes(self, built: List[Tuple[List[Any], ThreadPoolExecutor, List[int], list, list]]) -> None:
        self._extra_crop_lanes = built
        log_event(
            "INFO", "TRACKING_2P",
            f"Pipelined 2P crop lanes ready: {len(built) + 1 - self.duo_lane_offset} frames in flight, 2 crops each.",
        )

    def ensure_crop_lanes(self, lanes: int) -> bool:
        """
        2 dancers apart: in 2P lane 0 is the slot detectors and lanes 1.. get their own detector pair and
        pool. In 3P/4P the slot detectors are the squad's Lite ones, so every duo lane gets its own Full
        pair (`duo_lane_offset` = 1). With `background_warmup` the lanes are built on a helper thread and
        this returns False (the frame takes the synchronous 2P path) until they are ready.
        """
        if self.max_players < 2 or not self._slots_available() or self._slot_pool is None:
            return False
        lanes = max(1, min(4, int(lanes)))
        n_extra = lanes - 1 + self.duo_lane_offset
        if len(self._extra_crop_lanes) == n_extra:
            return True
        if self._extra_crop_lanes:
            self._close_extra_crop_lanes()
        if self.background_warmup:
            self._warm(
                "lanes",
                lambda: self._build_crop_lanes(n_extra),
                self._install_crop_lanes,
                self._discard_crop_lanes,
            )
            return False
        try:
            self._install_crop_lanes(self._build_crop_lanes(n_extra))
            return True
        except Exception as exc:
            self._close_extra_crop_lanes()
            log_event("WARN", "TRACKING_2P", f"Pipelined 2P crop lanes failed; using the synchronous 2P path: {exc}")
            return False

    # Pre-public name, kept for existing callers and tests (same function object)
    _ensure_crop_lanes = ensure_crop_lanes

    def _close_extra_crop_lanes(self) -> None:
        for dets, pool, _ts, _cb, _rb in getattr(self, "_extra_crop_lanes", []):
            _shutdown_pool_safely(pool, "extra_crop_lane_pool")
            for d in dets:
                _close_detector_safely(d, "extra_crop_lane_detector")
        self._extra_crop_lanes = []

    @property
    def duo_lane_offset(self) -> int:
        """Duo crop lanes skip the slot detectors in 3P/4P (Lite there; the duo keeps the Full model)."""
        return 1 if self.max_players >= 3 else 0

    def submit_video_crops(
        self,
        image_bgr: np.ndarray,
        timestamp_ms: int,
        crop_boxes: List[Tuple[float, float, float, float]],
        lane: int,
        *,
        max_crop_w: int = 256,
    ) -> Optional[Future]:
        """
        2P pipelined: cuts both players' crops from a BGR frame now and infers them on `lane` without
        waiting. Returns a Future resolving to `(crop_results, infer_ms)` where `crop_results` is what
        `detect_video_crops` returns, or None when the lane is not available. Lane `k` must not be given
        a new frame before its previous one was collected: the caller keeps at most `lanes` in flight.
        """
        if len(crop_boxes) != 2 or image_bgr is None or image_bgr.ndim != 3:
            return None
        lane = int(lane) + self.duo_lane_offset
        if lane > len(self._extra_crop_lanes) or not self._slots_available() or self._slot_pool is None:
            return None
        ih, iw = image_bgr.shape[:2]
        if iw < 32 or ih < 32:
            return None
        if lane == 0:
            dets, pool, last_ts = self._slot_detectors, self._slot_pool, self._slot_last_ts
            crop_bufs, resize_bufs = self._slot_crop_bufs, self._slot_resize_bufs
        else:
            dets, pool, last_ts, crop_bufs, resize_bufs = self._extra_crop_lanes[lane - 1]
        # Only the timestamps are taken here; each lane thread cuts, resizes and converts its own crop,
        # so the pose thread hands the frame over in microseconds.
        tss = [self._next_slot_ts(last_ts, s_idx, timestamp_ms) for s_idx in (0, 1)]
        t0 = time.perf_counter()

        def _cut_and_detect(s_idx: int, box: Tuple[float, float, float, float], ts: int) -> Optional[RawPoseDetection]:
            crop_in, _snapped = self._cut_one_crop(image_bgr, box, s_idx, crop_bufs, resize_bufs, max_crop_w, True)
            return self._detect_one_crop(dets[s_idx], crop_in, ts)

        futs = [
            (pool.submit(_cut_and_detect, s_idx, box, tss[s_idx]), self._snap_crop_box(box, iw, ih)[1])
            for s_idx, box in enumerate(crop_boxes)
        ]
        done: Future = Future()
        remaining = [len(futs)]
        lock = threading.Lock()

        def _one_done(_f: Future) -> None:
            with lock:
                remaining[0] -= 1
                last = remaining[0] == 0
            if last:
                infer_ms = (time.perf_counter() - t0) * 1000.0
                done.set_result((self._collect_crop_results(futs), infer_ms))

        for f, _ in futs:
            f.add_done_callback(_one_done)
        return done

    def reconfigure(
        self,
        *,
        max_players: int,
        detection_confidence: float,
        use_segmentation: bool,
        infer_quality_mode: str = "auto",
        segmentation_mode: str = "accurate",
        gpu_acceleration_enabled: bool = False,
    ) -> None:
        self.close()
        self.max_players = max(1, min(4, int(max_players)))
        self._slot_last_ts = [0] * self.max_players
        self._slot_crop_bufs = [None] * self.max_players
        self._slot_resize_bufs = [None] * self.max_players
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self.gpu_acceleration_enabled = bool(gpu_acceleration_enabled)
        self._init_detector()
        if self.background_warmup and self.max_players >= 2:
            self._prewarm_multi()

    def close(self) -> None:
        # Builds still in flight are dropped when they finish (their results are not installed)
        if hasattr(self, "_warm_lock"):
            self._cancel_warm("main", "slots", "lanes", "relay", "probe")
        self._close_extra_crop_lanes()
        self._close_slot_detectors()
        self._close_relay_detectors()
        self._close_probe()
        if self.detector is not None:
            try:
                self.detector.close()
                print("[TRACKER] MediaPipe Pose Landmarker terminated.")
            except Exception as exc:
                log_throttled("mp_close_main", "WARN", "TRACKING", f"Error closing MediaPipe landmarker: {exc}", interval_s=30.0)
            self.detector = None
        self._close_retired()
        self._main_last_ts = 0


__all__ = [
    "MediaPipePoseBackend",
    "resolve_mediapipe_model_path",
    "DEFAULT_MODEL_PATH",
]
