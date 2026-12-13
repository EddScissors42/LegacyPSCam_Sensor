"""
Skalitz Tracking Engine — Backend-Agnostic Core Contracts.

Defines the neutral data types and `PoseBackend` protocol that completely decouple
the Skalitz Tracking Engine (`skalitz/`) from MediaPipe, ONNX Runtime, CoreML,
Qt/UI, and OS-specific IPC layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, runtime_checkable
import numpy as np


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


__all__ = [
    "RawPoseDetection",
    "PoseBackend",
]
