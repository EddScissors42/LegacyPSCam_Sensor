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
from skalitz.logging_bridge import log_event
from skalitz.types import RawPoseDetection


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
        self._init_detector()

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

    def _init_detector(self) -> None:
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
            track_c = max(0.50, min(0.65, det_c))
            if self.low_fps_tracking:
                # At ~5-15 poses/s the body moves a lot between frames, so the region MediaPipe carries
                # over from the previous frame lags behind it and the pose's presence score dips. With the
                # usual 0.50 the pose is dropped and the next frame has to find the dancer from scratch
                # (pose_detector over the whole picture), which is what fails. Finding a new person keeps
                # the normal detection threshold; only an already followed pose is kept alive longer.
                pres_c = 0.38
                track_c = 0.30
            detector_num_poses = 1

        self._det_c = det_c
        self._pres_c = pres_c
        self._track_c = track_c
        # 3P/4P: the whole-picture search (used with 3+ dancers in view) and the squad crops use the
        # anatomical silhouette; the relay and duo lanes (up to 2 dancers in view) keep the neural one.
        use_neural_seg = bool(self.use_segmentation) and self.max_players < 3
        self.detector, delegate_label = self._create_single_landmarker(
            num_poses=detector_num_poses,
            det_c=det_c,
            pres_c=pres_c,
            track_c=track_c,
            use_neural_seg=use_neural_seg,
            allow_gpu_probe=True,
        )

        print(
            f"[TRACKER] MediaPipe Pose Landmarker ({self.model_variant}, {delegate_label}) initialized "
            f"(model={self.model_path.name}, num_poses={detector_num_poses}, det={det_c:.2f}, "
            f"pres={pres_c:.2f}, track={track_c:.2f}, infer={self.infer_quality_mode}, "
            f"seg={self.segmentation_mode}, low_fps_tracking={self.low_fps_tracking}, "
            f"cpu_threads={self.cpu_threads if SUPPORTS_CPU_NUM_THREADS else 1})."
        )

    def set_low_fps_tracking(self, enabled: bool) -> bool:
        """Switches the 1P landmarker's thresholds for a low pose rate; returns True if it was rebuilt.

        Only the main full-frame landmarker is recreated (its VIDEO state restarts, as after a lost
        pose); the 2P/4P crop slots and the 1P relay workers keep running untouched.
        """
        enabled = bool(enabled)
        if enabled == self.low_fps_tracking:
            return False
        self.low_fps_tracking = enabled
        if self.max_players != 1 or self.detector is None:
            return False
        try:
            self.detector.close()
        except Exception:
            pass
        self.detector = None
        self._main_last_ts = 0
        self._init_detector()
        return True

    def _ensure_slot_detectors(self) -> bool:
        """
        Lazily initializes `max_players` independent num_poses=1 detectors (one per slot so each
        dancer keeps isolated RunningMode.VIDEO tracking state) backed by a 2-worker ThreadPoolExecutor
        (caps concurrent XNNPACK pools at 2 to prevent L2/L3 cache thrashing in 3P/4P).
        In 3P/4P, automatically uses the bundled `pose_landmarker_lite.task` when available.
        """
        n_slots = self.max_players
        if len(self._slot_detectors) == n_slots and self._slot_pool is not None:
            return True
        if n_slots < 2:
            return False
        if self._slot_detectors:
            self._close_slot_detectors()
        try:
            det_c = max(0.42, min(0.65, float(self.detection_confidence)))
            pres_c = max(0.38, min(0.58, det_c * 0.85))
            track_c = max(0.35, min(0.55, det_c * 0.78))
            crop_model_path = (
                ModelManager.resolve_optional_lite_crop_model()
                if n_slots >= 3
                else None
            )
            self._slot_model_variant = "lite" if crop_model_path is not None else "full"
            dets = []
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
            self._slot_detectors = dets
            self._slot_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="MPMultiSlot")
            self._slot_last_ts = [0] * n_slots
            self._slot_crop_bufs = [None] * n_slots
            self._slot_resize_bufs = [None] * n_slots
            log_event(
                "INFO",
                "TRACKING_MULTI",
                f"Parallel {n_slots}P MediaPipe crop workers initialized "
                f"({n_slots}x num_poses=1 on 2-worker pool, model={self._slot_model_variant}).",
            )
            return True
        except Exception as exc:
            self._close_slot_detectors()
            log_event("WARN", "TRACKING_MULTI", f"Parallel {n_slots}P worker init failed; using full-frame: {exc}")
            return False

    def _close_slot_detectors(self) -> None:
        self._close_extra_crop_lanes()
        if self._slot_pool is not None:
            try:
                self._slot_pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            self._slot_pool = None
        for d in self._slot_detectors:
            try:
                d.close()
            except Exception:
                pass
        self._slot_detectors = []
        self._slot_last_ts = [0, 0]

    def set_relay_thread_init(self, callback: Optional[Callable[[int], None]]) -> None:
        """Registers an optional thread-initializer `cb(worker_idx)` for 1P relay worker threads."""
        self._relay_thread_init = callback

    def set_relay_worker_count(self, count: int) -> None:
        """Sets how many relay workers run side by side (2-4); takes effect before the first relay job."""
        count = max(2, min(4, int(count)))
        if count != self.relay_worker_count and self._relay_detectors:
            self._close_relay_detectors()
        self.relay_worker_count = count

    def _ensure_relay_detectors(self) -> bool:
        """
        Lazily initializes `relay_worker_count` independent `num_poses=1` MediaPipe PoseLandmarkers,
        each pinned to its own single-thread executor (`MP1PRelay0..3`), so 60 FPS cameras can
        pipeline consecutive frames in parallel while preserving strict per-worker monotonic
        timestamps and XNNPACK thread-local cache affinity. One MediaPipe call uses little of a
        multi-core CPU, so N workers give close to N times the poses per second (measured on an
        i5-1334U: 1/2/3/4 workers -> 14/27/41/53 poses/s, each pose 68-73 ms).
        Used by 1P, and by 2P while only one dancer is in view.
        """
        n = self.relay_worker_count
        if len(self._relay_detectors) == n and len(self._relay_pools) == n:
            return True
        try:
            dets = []
            pools: List[ThreadPoolExecutor] = []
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
            self._relay_detectors = dets
            self._relay_pools = pools
            self._relay_last_ts = [0] * n
            self._relay_next_idx = 0
            log_event(
                "INFO",
                "TRACKING_1P",
                f"{n}-Worker Pipelined MediaPipe Relay initialized ({n}x num_poses=1 workers, max_players={self.max_players}).",
            )
            return True
        except Exception as exc:
            self._close_relay_detectors()
            log_event("WARN", "TRACKING_1P", f"1P Relay worker init failed; using single-worker path: {exc}")
            return False

    def _close_relay_detectors(self) -> None:
        for pool in self._relay_pools:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        self._relay_pools = []
        for d in self._relay_detectors:
            try:
                d.close()
            except Exception:
                pass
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

    def submit_second_player_probe(self, image_rgb: np.ndarray, timestamp_ms: int) -> Optional[Future]:
        """
        Runs the 2P second-dancer search once, on its own thread, over a full RGB frame the caller
        no longer touches (the tracker paints the dancer it already follows grey, so one pose is
        enough). Returns a `Future` resolving to `List[RawPoseDetection]`, or `None` if this is not
        a 2P backend or the probe cannot start.
        """
        if self.max_players < 2:
            return None
        try:
            if self._probe_detector is None:
                self._probe_detector, _ = self._create_single_landmarker(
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
                    kwargs.update(initializer=init_cb, initargs=(len(self._relay_detectors),))
                self._probe_pool = ThreadPoolExecutor(**kwargs)
        except Exception as exc:
            self._close_probe()
            log_event("WARN", "TRACKING_2P", f"Second-player probe unavailable: {exc}")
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
            try:
                self._probe_pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        self._probe_pool = None
        if getattr(self, "_probe_detector", None) is not None:
            try:
                self._probe_detector.close()
            except Exception:
                pass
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
        if not self._ensure_slot_detectors() or self._slot_pool is None:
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
                try:
                    from skalitz.logging_bridge import log_throttled
                    log_throttled("mp_crop_err", "WARN", "TRACKING_2P", f"MediaPipe 2P crop inference error: {exc}", interval_s=5.0)
                except Exception:
                    pass
                out.append((None, snapped))
        return out

    def _ensure_crop_lanes(self, lanes: int) -> bool:
        """
        2 dancers apart: in 2P lane 0 is the slot detectors and lanes 1.. get their own detector pair and
        pool. In 3P/4P the slot detectors are the squad's Lite ones, so every duo lane gets its own Full
        pair (`duo_lane_offset` = 1).
        """
        if self.max_players < 2 or not self._ensure_slot_detectors() or self._slot_pool is None:
            return False
        lanes = max(1, min(4, int(lanes)))
        if len(self._extra_crop_lanes) == lanes - 1 + self.duo_lane_offset:
            return True
        self._close_extra_crop_lanes()
        try:
            det_c = max(0.42, min(0.65, float(self.detection_confidence)))
            pres_c = max(0.38, min(0.58, det_c * 0.85))
            track_c = max(0.35, min(0.55, det_c * 0.78))
            for lane in range(1, lanes + self.duo_lane_offset):
                dets = []
                for _ in range(2):
                    d, _ = self._create_single_landmarker(
                        num_poses=1, det_c=det_c, pres_c=pres_c, track_c=track_c,
                        use_neural_seg=bool(self.use_segmentation), allow_gpu_probe=False,
                    )
                    dets.append(d)
                pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"MP2PLane{lane}")
                self._extra_crop_lanes.append((dets, pool, [0, 0], [None, None], [None, None]))
            log_event(
                "INFO", "TRACKING_2P",
                f"Pipelined 2P crop lanes ready: {lanes} frames in flight, 2 crops each.",
            )
            return True
        except Exception as exc:
            self._close_extra_crop_lanes()
            log_event("WARN", "TRACKING_2P", f"Pipelined 2P crop lanes failed; using the synchronous 2P path: {exc}")
            return False

    def _close_extra_crop_lanes(self) -> None:
        for dets, pool, _ts, _cb, _rb in getattr(self, "_extra_crop_lanes", []):
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            for d in dets:
                try:
                    d.close()
                except Exception:
                    pass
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
        if lane > len(self._extra_crop_lanes) or not self._ensure_slot_detectors() or self._slot_pool is None:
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

    def close(self) -> None:
        self._close_extra_crop_lanes()
        self._close_slot_detectors()
        self._close_relay_detectors()
        self._close_probe()
        if self.detector is not None:
            try:
                self.detector.close()
                print("[TRACKER] MediaPipe Pose Landmarker terminated.")
            except Exception:
                pass
            self.detector = None
        self._main_last_ts = 0


__all__ = [
    "MediaPipePoseBackend",
    "resolve_mediapipe_model_path",
    "DEFAULT_MODEL_PATH",
]
