"""
Skalitz Tracking Engine — Backend-Agnostic Core Contracts.

Defines the neutral data types and `PoseBackend` protocol that completely decouple
the Skalitz Tracking Engine (`skalitz/`) from MediaPipe, ONNX Runtime, CoreML,
Qt/UI, and OS-specific IPC layers.
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable
import numpy as np

# Normalized (x0, y0, x1, y1) crop box in frame coordinates
CropBox = Tuple[float, float, float, float]


@dataclass
class RawPoseDetection:
    """
    Backend-agnostic pose detection emitted by any neural pose backend
    (MediaPipe, ONNX/DirectML, CoreML, etc.) for a single person in a frame.
    """
    world_landmarks: Any           # Sequence of 33 3D metric landmarks (.x, .y, .z, .visibility, .presence)
    norm_landmarks: Any            # Sequence of 33 normalized [0..1] landmarks
    segmentation_mask: Any = None  # Optional HxW float32 array or wrapper exposing .numpy_view()


@runtime_checkable
class PoseBackend(Protocol):
    """
    Protocol implemented by all neural pose estimation backends consumed by `SkalitzTracker`.
    """
    name: str
    model_variant: str

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        """Runs video-mode pose inference on a raw (un-mirrored) RGB frame."""
        ...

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
        """Re-initializes the underlying detector when player count, confidence, or seg mode changes."""
        ...

    def close(self) -> None:
        """Releases native detector resources cleanly."""
        ...


# -----------------------------------------------------------------------------
# Optional backend capabilities. The engine probes for them with the helpers below (getattr/hasattr),
# never with isinstance: these Protocols document the shape only and are not runtime_checkable.
# -----------------------------------------------------------------------------
class CropPoseBackend(Protocol):
    """
    Per-player crop inference. Optional members, probed by the engine:
      - `crops_ready() -> bool`: False while the crop detectors are still being built (missing means ready);
      - `supports_bgr_crops: bool`: only the literal `True` enables the BGR crop path.
    """

    def detect_video_crops(
        self,
        image_rgb: np.ndarray,
        timestamp_ms: int,
        crop_boxes: List[CropBox],
        *,
        max_crop_w: int = 256,
        src_is_bgr: bool = False,
        slot_indices: Optional[List[int]] = None,
    ) -> List[Tuple[Optional[RawPoseDetection], CropBox]]:
        """Infers one crop per box; each result pairs the detection (or None) with the snapped box."""
        ...


class PipelinedCropBackend(Protocol):
    """2P with both dancers apart: crops of consecutive frames inferred side by side on crop lanes."""

    relay_worker_count: int

    def submit_video_crops(
        self,
        image_bgr: np.ndarray,
        timestamp_ms: int,
        crop_boxes: List[CropBox],
        lane: int,
        *,
        max_crop_w: int = 256,
    ) -> Optional[Future]:
        """Future of `(crop_results, infer_ms)`, or None when the lane is unavailable."""
        ...

    def ensure_crop_lanes(self, lanes: int) -> bool:
        """True once `lanes` crop lanes are ready (missing means proceed)."""
        ...


class RelayPoseBackend(Protocol):
    """1P relay: whole-frame inference over `relay_worker_count` workers."""

    relay_worker_count: int

    def submit_video_relay(self, image_rgb: np.ndarray, timestamp_ms: int) -> Optional[Future]:
        """Future of `(List[RawPoseDetection], infer_ms)`, or None when the relay is unavailable."""
        ...

    def set_relay_worker_count(self, count: int) -> None:
        ...

    def set_relay_thread_init(self, callback: Optional[Callable[[int], None]]) -> None:
        ...


class SecondPlayerProbeBackend(Protocol):
    def submit_second_player_probe(self, image_rgb: np.ndarray, timestamp_ms: int) -> Optional[Future]:
        """Future of `List[RawPoseDetection]`, or None when the probe is unavailable."""
        ...


class LowFpsTrackingBackend(Protocol):
    low_fps_tracking: bool

    def set_low_fps_tracking(self, enabled: bool) -> bool:
        """Switches the low-FPS thresholds; True if the landmarker was rebuilt."""
        ...


class PoseBackendFactory(Protocol):
    """Builds the PoseBackend a `SkalitzTracker` uses (e.g. `pose_backends.create_pose_backend`)."""

    def __call__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        *,
        model_path: Optional[Path] = None,
        model_variant: Optional[str] = None,
        max_players: int = 1,
        detection_confidence: float = 0.50,
        use_segmentation: bool = True,
        infer_quality_mode: str = "auto",
        segmentation_mode: str = "accurate",
        gpu_accelerator: Any = None,
        use_lite_model: bool = False,
    ) -> PoseBackend:
        ...


# -----------------------------------------------------------------------------
# Capability probes: pure, tolerate None and duck-typed test doubles (SimpleNamespace, MagicMock).
# -----------------------------------------------------------------------------
def backend_detector_handle(backend: Any) -> Any:
    """The backend's native detector handle, or the backend itself when it exposes none."""
    return getattr(backend, "detector", backend)


def backend_takes_bgr_crops(backend: Any) -> bool:
    """True only when `supports_bgr_crops` is the literal True (a truthy Mock does not count)."""
    return getattr(backend, "supports_bgr_crops", False) is True


def backend_has_crops(backend: Any) -> bool:
    return hasattr(backend, "detect_video_crops")


def backend_relay_lanes(backend: Any) -> int:
    """Relay workers / crop lanes to use: `relay_worker_count` clamped to 2..4 (missing or 0 means 2)."""
    return max(2, min(4, int(getattr(backend, "relay_worker_count", 2) or 2)))


def backend_crops_ready(backend: Any) -> bool:
    """False while the crop detectors are still being built; a backend without `crops_ready` is ready."""
    ready = getattr(backend, "crops_ready", None)
    return True if ready is None else bool(ready())


def backend_crop_lane_ensurer(backend: Any) -> Optional[Callable[[int], bool]]:
    """The backend's `ensure_crop_lanes` (or its pre-public name `_ensure_crop_lanes`), or None."""
    ensure = getattr(backend, "ensure_crop_lanes", None)
    if ensure is None:
        ensure = getattr(backend, "_ensure_crop_lanes", None)
    return ensure


__all__ = [
    "RawPoseDetection",
    "PoseBackend",
    "CropBox",
    "CropPoseBackend",
    "PipelinedCropBackend",
    "RelayPoseBackend",
    "SecondPlayerProbeBackend",
    "LowFpsTrackingBackend",
    "PoseBackendFactory",
    "backend_detector_handle",
    "backend_takes_bgr_crops",
    "backend_has_crops",
    "backend_relay_lanes",
    "backend_crops_ready",
    "backend_crop_lane_ensurer",
]
