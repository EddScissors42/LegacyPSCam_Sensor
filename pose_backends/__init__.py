"""
Neural Pose Backends Package for Legacy PSCam Sensor.

Isolates third-party neural inference runtimes (currently Google MediaPipe Pose Landmarker;
extensible to ONNX Runtime / DirectML / CoreML) behind the backend-agnostic
`skalitz.types.PoseBackend` protocol.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from skalitz.types import PoseBackend


def create_pose_backend(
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
    """
    Factory creating the configured neural PoseBackend (`MediaPipePoseBackend`).
    """
    cfg_dict = cfg or {}
    from pose_backends.mediapipe.backend import MediaPipePoseBackend, default_pose_cpu_threads
    from skalitz.engine.gpu_accelerator import wants_mediapipe_gpu_delegate

    return MediaPipePoseBackend(
        model_path=model_path,
        model_variant=model_variant,
        max_players=max_players,
        detection_confidence=detection_confidence,
        use_segmentation=use_segmentation,
        infer_quality_mode=infer_quality_mode,
        segmentation_mode=segmentation_mode,
        gpu_acceleration_enabled=wants_mediapipe_gpu_delegate(cfg_dict),
        gpu_accelerator=gpu_accelerator,
        cpu_threads=1 if cfg_dict.get("low_end_mode", False) else default_pose_cpu_threads(cfg=cfg_dict),
        use_lite_model=bool(use_lite_model or cfg_dict.get("low_end_mode", False)),
        # Eco Mode runs at a low pose rate from the first frame
        low_fps_tracking=bool(cfg_dict.get("low_end_mode", False)) and bool(cfg_dict.get("low_fps_tracking_assist", True)),
        # Extra landmarkers are built on a helper thread, never on the pose thread mid-session
        background_warmup=bool(cfg_dict.get("background_model_warmup", True)),
    )


__all__ = ["create_pose_backend"]
