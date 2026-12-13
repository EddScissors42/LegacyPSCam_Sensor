"""
Unified GPU ONNX Runtime Wrapper for PlayStation Camera — Reworked.

Execution priority:
  1. ONNX Runtime DirectML (`DmlExecutionProvider`) — DX12 native GPU on NVIDIA, AMD, Intel
     (available automatically whenever `onnxruntime-directml` is installed on Python 3.11-3.14).
  2. OpenCV DNN OpenCL FP16 (`DNN_BACKEND_OPENCV` + `DNN_TARGET_OPENCL_FP16`) — zero-dependency
     GPU fallback running the exact same `.onnx` graph on Intel Iris Xe, AMD, and NVIDIA GPUs
     (including Python 3.15+ environments without an ORT DirectML wheel yet).
  3. Safe CPU fallback (`DNN_TARGET_CPU` / `CPUExecutionProvider`) if GPU initialization fails.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence
import cv2
import numpy as np


@dataclass
class DirectMLEnvInfo:
    """Hardware & runtime readiness snapshot for PlayStation Camera — Reworked."""
    provider_id: str          # "onnx_directml" | "onnx_opencl_fp16" | "onnx_cpu"
    provider_label: str       # Human-readable badge text
    gpu_name: str
    directml_available: bool
    opencl_available: bool
    models_cached: bool
    ready_for_gpu: bool


def _detect_ort_directml() -> bool:
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        return "DmlExecutionProvider" in providers
    except Exception:
        return False


def _detect_opencl_gpu() -> tuple[bool, str]:
    try:
        if not cv2.ocl.haveOpenCL():
            return False, "No GPU detected"
        prev = bool(cv2.ocl.useOpenCL())
        cv2.ocl.setUseOpenCL(True)
        dev = cv2.ocl.Device.getDefault()
        name = str(dev.name() or "").strip() or "OpenCL GPU"
        is_gpu = bool(int(dev.type()) & 4)
        cv2.ocl.setUseOpenCL(prev)
        return is_gpu, name
    except Exception:
        return False, "Unknown GPU"


def probe_directml_environment(cache_dir: Optional[Path] = None) -> DirectMLEnvInfo:
    """Non-blocking probe reporting DirectML / OpenCL FP16 GPU readiness & model cache status."""
    from .model_manager import PSCamReworkedModelManager

    has_dml = _detect_ort_directml()
    has_ocl, gpu_name = _detect_opencl_gpu()
    cached = PSCamReworkedModelManager.are_models_cached(cache_dir=cache_dir)

    if has_dml:
        return DirectMLEnvInfo(
            provider_id="onnx_directml",
            provider_label=f"DirectML GPU ({gpu_name})" if gpu_name != "No GPU detected" else "DirectML GPU",
            gpu_name=gpu_name,
            directml_available=True,
            opencl_available=has_ocl,
            models_cached=cached,
            ready_for_gpu=True,
        )
    if has_ocl:
        return DirectMLEnvInfo(
            provider_id="onnx_opencl_fp16",
            provider_label=f"OpenCL FP16 GPU ({gpu_name})",
            gpu_name=gpu_name,
            directml_available=False,
            opencl_available=True,
            models_cached=cached,
            ready_for_gpu=True,
        )
    return DirectMLEnvInfo(
        provider_id="onnx_cpu",
        provider_label="CPU ONNX (No DirectML/OpenCL GPU)",
        gpu_name=gpu_name,
        directml_available=False,
        opencl_available=False,
        models_cached=cached,
        ready_for_gpu=False,
    )


class OnnxGPUSession:
    """
    Runs an ONNX model on DirectML (primary) or OpenCV DNN OpenCL FP16 (zero-dep fallback)
    with a uniform `.run(nchw_float32) -> List[np.ndarray]` interface.
    """

    def __init__(self, model_path: Path, *, prefer_directml: bool = True) -> None:
        self.model_path = Path(model_path)
        self.provider_id: str = "onnx_cpu"
        self._ort_session = None
        self._ort_input_name: str = ""
        self._ort_output_names: List[str] = []
        self._cv_net = None
        self._cv_output_names: List[str] = []
        self._init_runtime(prefer_directml=prefer_directml)

    def _init_runtime(self, *, prefer_directml: bool) -> None:
        # 1. Try ONNX Runtime DirectML first (DX12 native GPU)
        if prefer_directml:
            try:
                import onnxruntime as ort
                avail = ort.get_available_providers()
                if "DmlExecutionProvider" in avail:
                    sess_opts = ort.SessionOptions()
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    sess_opts.enable_mem_pattern = False  # Required by DirectML EP
                    sess = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=sess_opts,
                        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                    )
                    active_eps = sess.get_providers()
                    self._ort_session = sess
                    self._ort_input_name = sess.get_inputs()[0].name
                    self._ort_output_names = [o.name for o in sess.get_outputs()]
                    self.provider_id = (
                        "onnx_directml" if "DmlExecutionProvider" in active_eps else "onnx_cpu"
                    )
                    return
            except Exception as exc:
                print(f"[PSCAM-REWORKED] DirectML session init skipped ({self.model_path.name}): {exc}")
                self._ort_session = None

        # 2. Fallback to OpenCV DNN OpenCL FP16 / OpenCL / CPU (zero extra dependencies)
        net = cv2.dnn.readNetFromONNX(str(self.model_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        has_ocl, _ = _detect_opencl_gpu()
        if has_ocl:
            try:
                cv2.ocl.setUseOpenCL(True)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL_FP16)
                self.provider_id = "onnx_opencl_fp16"
            except Exception:
                try:
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                    self.provider_id = "onnx_opencl"
                except Exception:
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.provider_id = "onnx_cpu"
        else:
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.provider_id = "onnx_cpu"

        self._cv_net = net
        self._cv_output_names = list(net.getUnconnectedOutLayersNames())

    def run(self, nchw_input: np.ndarray) -> List[np.ndarray]:
        """Executes forward pass on a contiguous float32 (1, 3, H, W) tensor."""
        blob = np.ascontiguousarray(nchw_input, dtype=np.float32)
        if self._ort_session is not None:
            outputs = self._ort_session.run(self._ort_output_names, {self._ort_input_name: blob})
            return [np.asarray(o, dtype=np.float32) for o in outputs]

        if self._cv_net is not None:
            self._cv_net.setInput(blob)
            try:
                outs: Sequence[np.ndarray] = self._cv_net.forward(self._cv_output_names)
            except cv2.error:
                # Some drivers reject FP16 layers; transparently downgrade to OpenCL FP32 or CPU
                if self.provider_id == "onnx_opencl_fp16":
                    self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
                    self.provider_id = "onnx_opencl"
                    self._cv_net.setInput(blob)
                    try:
                        outs = self._cv_net.forward(self._cv_output_names)
                    except cv2.error:
                        self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                        self.provider_id = "onnx_cpu"
                        self._cv_net.setInput(blob)
                        outs = self._cv_net.forward(self._cv_output_names)
                else:
                    self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    self.provider_id = "onnx_cpu"
                    self._cv_net.setInput(blob)
                    outs = self._cv_net.forward(self._cv_output_names)
            return [np.asarray(o, dtype=np.float32) for o in outs]

        raise RuntimeError("OnnxGPUSession is closed or uninitialized.")

    def close(self) -> None:
        self._ort_session = None
        self._cv_net = None


__all__ = ["DirectMLEnvInfo", "probe_directml_environment", "OnnxGPUSession"]
