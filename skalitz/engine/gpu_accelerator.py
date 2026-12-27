"""
Experimental GPU Acceleration & Telemetry Subsystem for Legacy PSCam Sensor.

Provides:
  1. Hardware discovery for OpenCV OpenCL (NVIDIA, AMD, Intel) and non-intrusive
     availability checks for MediaPipe GPU delegate & future DirectML/ONNX backends.
  2. Auto-Benchmark Guard: measures fused OpenCL (UMat) vs CPU preprocessing latency
     on the user's actual hardware and falls back automatically to CPU when OpenCL
     transfer overhead would reduce framerate (e.g. bandwidth-limited iGPUs).
  3. Fused OpenCL UMat operations for inference preprocessing (resize + gamma LUT +
     BGR->RGB) and cached-map stereo rectification (cv2.remap).
  4. Structured runtime telemetry (backend, preproc/infer latency EMAs, GPU vs CPU
     frame counts, fallback counters) consumed by SessionLogger and ExperimentalPage.
  5. Clean `GPUPoseBackend` protocol paving a zero-refactor transition to a future
     DirectML / ONNX neural inference provider (Option B).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import sys
import threading
import time
from typing import Any, Dict, Optional, Protocol, Tuple, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class GPUPoseBackend(Protocol):
    """
    Extension hook for future hardware-accelerated neural pose backends
    (e.g. DirectML via onnxruntime-directml). Not required for OpenCL Option A.
    """

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def warmup(self) -> None: ...

    def infer(self, frame_rgb: np.ndarray, timestamp_ms: int) -> Any: ...

    def close(self) -> None: ...


@dataclass
class GPUCapabilities:
    """Snapshot of detected GPU hardware, benchmark metrics, and active acceleration state."""

    opencl_available: bool = False
    device_name: str = "None"
    vendor_name: str = "Unknown"
    driver_version: str = ""
    device_type: str = "None"
    compute_units: int = 0
    mp_gpu_supported: Optional[bool] = None
    mp_gpu_reason: str = "Not probed yet"
    directml_available: bool = False
    bench_ran: bool = False
    bench_cpu_ms: float = 0.0
    bench_gpu_ms: float = 0.0
    bench_speedup: float = 0.0
    requested_enabled: bool = False
    active_backend: str = "cpu_disabled"  # "opencl_aux" | "opencl" | "cpu_fallback" | "cpu_disabled"
    neural_backend: str = "mediapipe_cpu"  # "mediapipe_cpu" | "mediapipe_gpu" | future "onnx_directml"
    aux_cap_hz: int = 30
    status_reason: str = "Disabled in settings"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _classify_opencl_device_type(type_mask: int, device_name: str, vendor_name: str) -> str:
    """Classifies an OpenCL device type bitmask into a human-friendly label."""
    # CL_DEVICE_TYPE_CPU = 2, CL_DEVICE_TYPE_GPU = 4, CL_DEVICE_TYPE_ACCELERATOR = 8
    if type_mask & 4:
        low_name = f"{vendor_name} {device_name}".lower()
        if "intel" in low_name and "arc" not in low_name:
            return "iGPU"
        if "radeon(tm) graphics" in low_name or "vega" in low_name:
            return "iGPU"
        return "GPU"
    if type_mask & 8:
        return "Accelerator"
    if type_mask & 2:
        return "CPU"
    return "Unknown"


class GPUAccelerator:
    """
    Thread-safe coordinator for Experimental GPU Acceleration (OpenCV OpenCL +
    dynamic MediaPipe GPU delegate probing + future DirectML/ONNX neural backend hook).
    """

    SPEEDUP_THRESHOLD = 1.02  # Require >=2% measured win over CPU before engaging synchronous OpenCL hot-path
    AUX_MAX_GPU_MS_IGPU = 8.0  # Safe asynchronous auxiliary budget for iGPUs (Intel Iris Xe / AMD Vega)
    AUX_MAX_GPU_MS_DGPU = 10.0  # Safe asynchronous auxiliary budget for discrete GPUs
    AUX_MIN_SPEEDUP = 1.0  # The 5th-thread assist runs only if the GPU is at least as fast as the CPU

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.caps = GPUCapabilities()
        self._probed = False
        self._custom_neural_backend: Optional[GPUPoseBackend] = None

        # Cached GPU-resident remap tables (strong refs prevent id() aliasing) & gamma LUTs (content-keyed)
        self._remap_cache: Dict[str, Tuple[Any, Any, Any, Any]] = {}
        self._lut_umat_cache: Tuple[Optional[bytes], Any] = (None, None)

        # Per-session runtime telemetry counters
        self.frames_gpu: int = 0
        self.frames_cpu: int = 0
        self.stereo_remap_gpu: int = 0
        self.stereo_remap_cpu: int = 0
        self.fallback_count: int = 0
        self.last_preproc_ms: float = 0.0
        self.preproc_ms_ema: float = 0.0
        self.last_infer_ms: float = 0.0
        self.infer_ms_ema: float = 0.0
        # 5th-Thread GPU Camera Assist telemetry
        self.aux_jobs_completed: int = 0
        self.aux_cache_hits: int = 0
        self.aux_cache_misses: int = 0
        self.aux_throttled_events: int = 0
        self.aux_ms_ema: float = 0.0
        self._last_error: str = ""

    # ------------------------------------------------------------------
    # Properties & Future Option-B Extension Hook
    # ------------------------------------------------------------------
    @property
    def is_opencl_active(self) -> bool:
        """True only when synchronous OpenCL hot-path beats CPU (dGPUs / forced)."""
        return self.caps.active_backend == "opencl"

    @property
    def is_opencl_aux_active(self) -> bool:
        """True when the 5th-thread asynchronous GPU Camera Assist worker should run."""
        return self.caps.active_backend in ("opencl_aux", "opencl")

    @property
    def active_backend(self) -> str:
        return self.caps.active_backend

    def register_neural_backend(self, backend: Optional[GPUPoseBackend]) -> None:
        """Registers an optional external neural GPU pose backend (e.g. DirectML/ONNX)."""
        with self._lock:
            self._custom_neural_backend = backend
            if backend is not None and backend.is_available():
                self.caps.neural_backend = backend.name

    def get_neural_backend(self) -> Optional[GPUPoseBackend]:
        with self._lock:
            return self._custom_neural_backend

    def record_neural_backend(self, backend_id: str, detail: str = "") -> None:
        """Records the active neural inference backend (e.g. 'onnx_directml', 'onnx_opencl_fp16')."""
        with self._lock:
            self.caps.neural_backend = str(backend_id or "mediapipe_cpu")
            if detail:
                self.caps.mp_gpu_reason = str(detail)

    # ------------------------------------------------------------------
    # Hardware Discovery & Auto-Benchmark Guard
    # ------------------------------------------------------------------
    def probe_hardware(self, force_reprobe: bool = False) -> GPUCapabilities:
        """Detects OpenCV OpenCL GPU adapter and optional DirectML availability without blocking."""
        with self._lock:
            if self._probed and not force_reprobe:
                return self.caps

            self.caps.directml_available = importlib.util.find_spec("onnxruntime") is not None

            try:
                has_ocl = bool(cv2.ocl.haveOpenCL())
            except Exception:
                has_ocl = False

            if has_ocl:
                prev_use = False
                try:
                    prev_use = bool(cv2.ocl.useOpenCL())
                    cv2.ocl.setUseOpenCL(True)
                    dev = cv2.ocl.Device.getDefault()
                    dev_name = str(dev.name() or "").strip()
                    vendor = str(dev.vendorName() or "").strip()
                    version = str(dev.version() or "").strip()
                    dev_type_mask = int(dev.type()) if hasattr(dev, "type") else 0
                    cu = int(dev.maxComputeUnits()) if hasattr(dev, "maxComputeUnits") else 0

                    if dev_name and (dev_type_mask & 4):
                        self.caps.opencl_available = True
                        self.caps.device_name = dev_name
                        self.caps.vendor_name = vendor or "Unknown"
                        self.caps.driver_version = version
                        self.caps.device_type = _classify_opencl_device_type(dev_type_mask, dev_name, vendor)
                        self.caps.compute_units = cu
                    else:
                        self.caps.opencl_available = False
                        self.caps.device_name = dev_name or "No GPU OpenCL device"
                        self.caps.vendor_name = vendor or "Unknown"
                        self.caps.driver_version = version
                        self.caps.device_type = _classify_opencl_device_type(dev_type_mask, dev_name, vendor)
                except Exception as exc:
                    self.caps.opencl_available = False
                    self.caps.device_name = "Unavailable"
                    self.caps.status_reason = f"OpenCL probe failed: {exc}"
                finally:
                    try:
                        if self.caps.active_backend != "opencl":
                            cv2.ocl.setUseOpenCL(prev_use if self.caps.requested_enabled else False)
                    except Exception:
                        pass
            else:
                self.caps.opencl_available = False
                self.caps.device_name = "None"
                self.caps.vendor_name = "None"
                self.caps.device_type = "None"

            self._probed = True
            return self.caps

    def run_micro_benchmark(
        self,
        width: int = 1280,
        height: int = 800,
        target_w: int = 640,
        target_h: int = 400,
        iterations: int = 16,
    ) -> Tuple[float, float, float]:
        """
        Benchmarks CPU vs fused OpenCL UMat preprocessing (single upload -> resize -> LUT ->
        BGR2RGB -> single download) on a synthetic frame matching PS4 Camera / HD Webcam size.
        Returns (cpu_ms, gpu_ms, speedup).
        """
        with self._lock:
            if not self._probed:
                self.probe_hardware()
            if not self.caps.opencl_available:
                self.caps.bench_ran = False
                self.caps.bench_cpu_ms = 0.0
                self.caps.bench_gpu_ms = 0.0
                self.caps.bench_speedup = 0.0
                return 0.0, 0.0, 0.0

            iters = max(4, int(iterations))
            rng = np.random.default_rng(42)
            frame = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
            lut = np.array([min(255, int(((i / 255.0) ** 0.78) * 255)) for i in range(256)], dtype=np.uint8)

            prev_use = bool(cv2.ocl.useOpenCL())
            try:
                # 1. CPU baseline (preallocated buffers matching PoseTracker hot-path)
                cv2.ocl.setUseOpenCL(False)
                dst_bgr = np.empty((target_h, target_w, 3), dtype=np.uint8)
                dst_rgb = np.empty((target_h, target_w, 3), dtype=np.uint8)
                # 2 warmup runs
                for _ in range(2):
                    cv2.resize(frame, (target_w, target_h), dst=dst_bgr, interpolation=cv2.INTER_AREA)
                    cv2.LUT(dst_bgr, lut, dst=dst_bgr)
                    cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2RGB, dst=dst_rgb)

                t0 = time.perf_counter()
                for _ in range(iters):
                    cv2.resize(frame, (target_w, target_h), dst=dst_bgr, interpolation=cv2.INTER_AREA)
                    cv2.LUT(dst_bgr, lut, dst=dst_bgr)
                    cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2RGB, dst=dst_rgb)
                cpu_ms = ((time.perf_counter() - t0) * 1000.0) / float(iters)

                # 2. Fused OpenCL UMat pipeline (1 upload, cached LUT UMat, 1 download)
                cv2.ocl.setUseOpenCL(True)
                u_lut = cv2.UMat(lut)
                for _ in range(3):
                    u_in = cv2.UMat(frame)
                    u_res = cv2.resize(u_in, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    u_lut_out = cv2.LUT(u_res, u_lut)
                    u_rgb = cv2.cvtColor(u_lut_out, cv2.COLOR_BGR2RGB)
                    _ = u_rgb.get()

                t1 = time.perf_counter()
                for _ in range(iters):
                    u_in = cv2.UMat(frame)
                    u_res = cv2.resize(u_in, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    u_lut_out = cv2.LUT(u_res, u_lut)
                    u_rgb = cv2.cvtColor(u_lut_out, cv2.COLOR_BGR2RGB)
                    _ = u_rgb.get()
                gpu_ms = ((time.perf_counter() - t1) * 1000.0) / float(iters)

                speedup = cpu_ms / max(0.001, gpu_ms)
                self.caps.bench_ran = True
                self.caps.bench_cpu_ms = round(cpu_ms, 3)
                self.caps.bench_gpu_ms = round(gpu_ms, 3)
                self.caps.bench_speedup = round(speedup, 3)
                return self.caps.bench_cpu_ms, self.caps.bench_gpu_ms, self.caps.bench_speedup
            except Exception as exc:
                self._last_error = f"OpenCL benchmark failed: {exc}"
                self.caps.bench_ran = False
                self.caps.bench_speedup = 0.0
                return 0.0, 0.0, 0.0
            finally:
                try:
                    cv2.ocl.setUseOpenCL(prev_use)
                except Exception:
                    pass

    def configure(
        self,
        enabled: bool,
        *,
        force_opencl: bool = False,
        run_benchmark: bool = True,
    ) -> GPUCapabilities:
        """
        Enables or disables Experimental GPU Acceleration with Auto-Benchmark Guard.
        Safe to call from a background thread or at session startup.
        """
        with self._lock:
            self.caps.requested_enabled = bool(enabled)
            self.probe_hardware()

            if not enabled:
                self._clear_gpu_caches()
                try:
                    cv2.ocl.setUseOpenCL(False)
                except Exception:
                    pass
                self.caps.active_backend = "cpu_disabled"
                self.caps.status_reason = "Disabled in settings"
                return self.caps

            if not self.caps.opencl_available:
                try:
                    cv2.ocl.setUseOpenCL(False)
                except Exception:
                    pass
                self.caps.active_backend = "cpu_fallback"
                self.caps.status_reason = "No compatible OpenCL GPU detected"
                return self.caps

            if run_benchmark and not self.caps.bench_ran:
                self.run_micro_benchmark()

            is_igpu = (self.caps.device_type == "iGPU")
            self.caps.aux_cap_hz = 30 if is_igpu else 60
            max_aux_ms = self.AUX_MAX_GPU_MS_IGPU if is_igpu else self.AUX_MAX_GPU_MS_DGPU

            if force_opencl or (self.caps.bench_ran and self.caps.bench_speedup >= self.SPEEDUP_THRESHOLD):
                try:
                    cv2.ocl.setUseOpenCL(True)
                    self.caps.active_backend = "opencl"
                    if self.caps.bench_ran:
                        self.caps.status_reason = (
                            f"Active via OpenCL + 5th Thread ({self.caps.bench_gpu_ms:.2f} ms vs "
                            f"{self.caps.bench_cpu_ms:.2f} ms CPU, {self.caps.bench_speedup:.2f}x)"
                        )
                    else:
                        self.caps.status_reason = "Active via OpenCL + 5th Thread (forced)"
                except Exception as exc:
                    self.caps.active_backend = "cpu_fallback"
                    self.caps.status_reason = f"OpenCL activation error: {exc}"
            elif (
                self.caps.bench_ran
                and 0.0 < self.caps.bench_gpu_ms <= max_aux_ms
                # Never when the GPU measured slower than the CPU: an iGPU also draws the game, and
                # a slower assist only adds contention (Iris Xe: 1.17 ms GPU vs 0.80 ms CPU).
                and self.caps.bench_speedup >= self.AUX_MIN_SPEEDUP
            ):
                # 5th-Thread Lightweight GPU Camera Assist (ideal for Intel Iris Xe / AMD Vega iGPUs):
                # keeps Pose preprocessing on fast AVX2 CPU while offloading parallel camera BGRA prep to GPU.
                try:
                    cv2.ocl.setUseOpenCL(True)
                    self.caps.active_backend = "opencl_aux"
                    self.caps.status_reason = (
                        f"Active 5th-Thread GPU Assist ({self.caps.device_type}, "
                        f"{self.caps.aux_cap_hz} Hz Eco Cap, {self.caps.bench_gpu_ms:.2f} ms)"
                    )
                except Exception as exc:
                    self.caps.active_backend = "cpu_fallback"
                    self.caps.status_reason = f"OpenCL 5th-thread activation error: {exc}"
            else:
                self._clear_gpu_caches()
                try:
                    cv2.ocl.setUseOpenCL(False)
                except Exception:
                    pass
                self.caps.active_backend = "cpu_fallback"
                if self.caps.bench_ran:
                    if self.caps.bench_gpu_ms > max_aux_ms:
                        self.caps.status_reason = (
                            f"GPU exceeded safe aux budget ({self.caps.bench_gpu_ms:.2f} ms > {max_aux_ms:.1f} ms); using CPU"
                        )
                    elif self.caps.bench_gpu_ms > 0.0 and self.caps.bench_speedup < self.AUX_MIN_SPEEDUP:
                        self.caps.status_reason = (
                            f"GPU slower than CPU ({self.caps.bench_gpu_ms:.2f} ms vs "
                            f"{self.caps.bench_cpu_ms:.2f} ms CPU, {self.caps.bench_speedup:.2f}x); using CPU"
                        )
                    else:
                        self.caps.status_reason = "OpenCL benchmark returned invalid timing; using CPU"
                else:
                    self.caps.status_reason = "OpenCL benchmark did not succeed; using CPU"

            return self.caps

    def record_mediapipe_probe(self, supported: bool, reason: str = "") -> None:
        """Records the outcome of probing MediaPipe Pose BaseOptions(delegate=GPU)."""
        with self._lock:
            self.caps.mp_gpu_supported = bool(supported)
            self.caps.mp_gpu_reason = str(reason or ("GPU delegate active" if supported else "Unsupported"))
            if supported:
                self.caps.neural_backend = "mediapipe_gpu"
            elif self._custom_neural_backend is None:
                self.caps.neural_backend = "mediapipe_cpu"

    def _clear_gpu_caches(self) -> None:
        with self._lock:
            self._remap_cache.clear()
            self._lut_umat_cache = (None, None)

    def reset_session_stats(self) -> None:
        """Resets per-session telemetry counters without invalidating hardware probe/benchmark cache."""
        with self._lock:
            self.frames_gpu = 0
            self.frames_cpu = 0
            self.stereo_remap_gpu = 0
            self.stereo_remap_cpu = 0
            self.fallback_count = 0
            self.last_preproc_ms = 0.0
            self.preproc_ms_ema = 0.0
            self.last_infer_ms = 0.0
            self.infer_ms_ema = 0.0
            self.aux_jobs_completed = 0
            self.aux_cache_hits = 0
            self.aux_cache_misses = 0
            self.aux_throttled_events = 0
            self.aux_ms_ema = 0.0
            self._last_error = ""

    def record_aux_cache_hit(self) -> None:
        with self._lock:
            self.aux_cache_hits += 1

    def record_aux_cache_miss(self) -> None:
        with self._lock:
            self.aux_cache_misses += 1

    def record_aux_throttled(self) -> None:
        with self._lock:
            self.aux_throttled_events += 1

    def prepare_ipc_bgra_opencl(
        self,
        frame_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 480,
        mirror: bool = True,
    ) -> Tuple[np.ndarray, float, float]:
        """
        5th-Thread GPU Camera Assist worker operation:
        Performs a single fused OpenCL UMat pipeline (upload -> resize 640x480 -> flip -> BGR2BGRA -> download)
        in parallel with CPU MediaPipe pose inference, offloading BGRA conversion off the CPU.
        Returns (bgra_640x480_uint8, mean_luma, elapsed_ms).
        """
        if not self.is_opencl_aux_active or not cv2.ocl.useOpenCL():
            raise RuntimeError("OpenCL auxiliary worker is inactive")
        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        u_work = cv2.UMat(frame_bgr)
        if fw != target_w or fh != target_h:
            u_work = cv2.resize(u_work, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        if mirror:
            u_work = cv2.flip(u_work, 1)
        u_bgra = cv2.cvtColor(u_work, cv2.COLOR_BGR2BGRA)
        bgra_out = u_bgra.get()
        # Ultra-cheap strided luminance probe on the already-downloaded buffer (<0.02 ms)
        mean_luma = float(bgra_out[::16, ::16, :3].mean())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.aux_jobs_completed += 1
            self.aux_ms_ema = elapsed_ms if self.aux_ms_ema <= 0.0 else (0.90 * self.aux_ms_ema + 0.10 * elapsed_ms)
        return bgra_out, mean_luma, elapsed_ms

    def _record_opencl_fallback(self, context: str, exc: Exception) -> None:
        with self._lock:
            self.fallback_count += 1
            self._last_error = f"OpenCL {context} fallback: {exc}"
            if self.fallback_count >= 3:
                self.caps.active_backend = "cpu_fallback"
                self.caps.status_reason = f"Runtime fallback after OpenCL error: {exc}"
                try:
                    cv2.ocl.setUseOpenCL(False)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Hot-Path Vision Operations (Fused OpenCL UMat <-> Fast CPU)
    # ------------------------------------------------------------------
    def preprocess_for_inference(
        self,
        frame_bgr: np.ndarray,
        target_w: int,
        target_h: int,
        gamma_lut: Optional[np.ndarray] = None,
        dst_bgr: Optional[np.ndarray] = None,
        dst_rgb: Optional[np.ndarray] = None,
        need_bgr: bool = True,
        interpolation: int = cv2.INTER_AREA,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Executes resize + BGR->RGB conversion + optional low-light gamma LUT (strictly on RGB).
        Uses fused OpenCL UMat when active, falling back seamlessly to CPU on error.
        When `need_bgr=False`, skips the secondary GPU->CPU `u_work.get()` readback (halving PCIe traffic).
        Returns (bgr_out, rgb_out, elapsed_ms).
        """
        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        needs_resize = (fw != target_w or fh != target_h)

        if self.is_opencl_active:
            try:
                u_work = cv2.UMat(frame_bgr)
                if needs_resize:
                    u_work = cv2.resize(u_work, (target_w, target_h), interpolation=interpolation)
                u_rgb = cv2.cvtColor(u_work, cv2.COLOR_BGR2RGB)
                if gamma_lut is not None:
                    lut_key = gamma_lut.tobytes()
                    with self._lock:
                        if self._lut_umat_cache[0] != lut_key or self._lut_umat_cache[1] is None:
                            self._lut_umat_cache = (lut_key, cv2.UMat(gamma_lut))
                        u_lut = self._lut_umat_cache[1]
                    u_rgb = cv2.LUT(u_rgb, u_lut)
                rgb_out = u_rgb.get()
                if need_bgr and needs_resize:
                    bgr_out = u_work.get()
                else:
                    bgr_out = frame_bgr
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._record_preproc(elapsed_ms, used_gpu=True)
                return bgr_out, rgb_out, elapsed_ms
            except Exception as exc:
                self._record_opencl_fallback("preprocess", exc)

        # Fast CPU path reusing preallocated buffers
        if needs_resize:
            if dst_bgr is None or dst_bgr.shape != (target_h, target_w, 3):
                dst_bgr = np.empty((target_h, target_w, 3), dtype=np.uint8)
            cv2.resize(frame_bgr, (target_w, target_h), dst=dst_bgr, interpolation=interpolation)
            bgr_out = dst_bgr
        else:
            bgr_out = frame_bgr

        if dst_rgb is None or dst_rgb.shape != (target_h, target_w, 3):
            dst_rgb = np.empty((target_h, target_w, 3), dtype=np.uint8)
        cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB, dst=dst_rgb)
        if gamma_lut is not None:
            cv2.LUT(dst_rgb, gamma_lut, dst=dst_rgb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_preproc(elapsed_ms, used_gpu=False)
        return bgr_out, dst_rgb, elapsed_ms

    def remap_stereo(
        self,
        frame: np.ndarray,
        map1: np.ndarray,
        map2: np.ndarray,
        cache_key: str = "default",
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """Executes cv2.remap using cached OpenCL UMat maps when OpenCL is active, else CPU."""
        if self.is_opencl_active:
            try:
                with self._lock:
                    cached = self._remap_cache.get(cache_key)
                    if cached is None or cached[0] is not map1 or cached[1] is not map2:
                        u_m1 = cv2.UMat(map1)
                        u_m2 = cv2.UMat(map2)
                        self._remap_cache[cache_key] = (map1, map2, u_m1, u_m2)
                    else:
                        u_m1, u_m2 = cached[2], cached[3]
                out = cv2.remap(cv2.UMat(frame), u_m1, u_m2, interpolation).get()
                with self._lock:
                    self.stereo_remap_gpu += 1
                return out
            except Exception as exc:
                self._record_opencl_fallback("remap", exc)
        with self._lock:
            self.stereo_remap_cpu += 1
        return cv2.remap(frame, map1, map2, interpolation)

    def _record_preproc(self, elapsed_ms: float, used_gpu: bool) -> None:
        with self._lock:
            self.last_preproc_ms = float(elapsed_ms)
            if self.preproc_ms_ema <= 0.0:
                self.preproc_ms_ema = float(elapsed_ms)
            else:
                self.preproc_ms_ema = 0.90 * self.preproc_ms_ema + 0.10 * float(elapsed_ms)
            if used_gpu:
                self.frames_gpu += 1
            else:
                self.frames_cpu += 1

    def record_inference_time(self, infer_ms: float) -> None:
        """Records pose neural inference duration (ms) for unified telemetry."""
        val = max(0.0, float(infer_ms))
        with self._lock:
            self.last_infer_ms = val
            if self.infer_ms_ema <= 0.0:
                self.infer_ms_ema = val
            else:
                self.infer_ms_ema = 0.90 * self.infer_ms_ema + 0.10 * val

    # ------------------------------------------------------------------
    # Telemetry & UI Readouts
    # ------------------------------------------------------------------
    def get_telemetry_snapshot(self) -> Dict[str, Any]:
        """Returns a complete snapshot of hardware, benchmark, and live session GPU metrics."""
        with self._lock:
            snap = self.caps.to_dict()
            snap.update(
                {
                    "frames_gpu": self.frames_gpu,
                    "frames_cpu": self.frames_cpu,
                    "stereo_remap_gpu": self.stereo_remap_gpu,
                    "stereo_remap_cpu": self.stereo_remap_cpu,
                    "fallback_count": self.fallback_count,
                    "last_preproc_ms": round(self.last_preproc_ms, 3),
                    "preproc_ms_ema": round(self.preproc_ms_ema, 3),
                    "last_infer_ms": round(self.last_infer_ms, 3),
                    "infer_ms_ema": round(self.infer_ms_ema, 3),
                    "aux_jobs_completed": self.aux_jobs_completed,
                    "aux_cache_hits": self.aux_cache_hits,
                    "aux_cache_misses": self.aux_cache_misses,
                    "aux_throttled_events": self.aux_throttled_events,
                    "aux_ms_ema": round(self.aux_ms_ema, 3),
                    "last_error": self._last_error,
                }
            )
            return snap

    def get_ui_status_summary(self) -> Tuple[str, str]:
        """Returns (tone: 'ok'|'warn'|'neutral', display_text) for the ExperimentalPage status pill."""
        with self._lock:
            c = self.caps
            dev_label = c.device_name if c.opencl_available else "No compatible graphics card detected"
            if not c.requested_enabled:
                if c.opencl_available:
                    return ("neutral", f"Detected: {dev_label} — Off")
                return ("neutral", f"{dev_label} — Off")

            if c.active_backend == "opencl_aux":
                mode_tag = "Eco Mode" if c.device_type == "iGPU" else "Background Assist"
                return ("ok", f"Active • {dev_label} ({mode_tag})")

            if c.active_backend == "opencl":
                return ("ok", f"Active • {dev_label}")

            if c.opencl_available:
                return ("warn", f"Using CPU — {dev_label} did not meet performance target")
            return ("warn", "Using CPU — No compatible graphics card detected")


_GPU_SINGLETON: Optional[GPUAccelerator] = None
_GPU_SINGLETON_LOCK = threading.Lock()


def get_gpu_accelerator() -> GPUAccelerator:
    """Returns the process-wide GPUAccelerator singleton."""
    global _GPU_SINGLETON
    with _GPU_SINGLETON_LOCK:
        if _GPU_SINGLETON is None:
            _GPU_SINGLETON = GPUAccelerator()
        return _GPU_SINGLETON


def wants_mediapipe_gpu_delegate(cfg: Optional[Dict[str, Any]]) -> bool:
    """
    Whether the MediaPipe pose model should try its GPU delegate (it falls back to CPU on failure).

    Windows / Linux: only with Settings -> Experimental -> GPU Assist (`gpu_acceleration_enabled`).
    macOS: also on by default (`macos_gpu_delegate`): Apple Silicon runs the full model about 2x faster
    on Metal with the same landmarks. This does not turn on the OpenCL auxiliary path.
    """
    c = cfg or {}
    if bool(c.get("gpu_acceleration_enabled", False)):
        return True
    return sys.platform == "darwin" and bool(c.get("macos_gpu_delegate", True))


__all__ = [
    "wants_mediapipe_gpu_delegate",
    "GPUPoseBackend",
    "GPUCapabilities",
    "GPUAccelerator",
    "get_gpu_accelerator",
]
