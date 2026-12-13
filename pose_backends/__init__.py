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
) -> PoseBackend:
    """
    Factory creating the configured neural PoseBackend.
    Selects the experimental GPU `OnnxDirectMLPoseBackend` ONLY when
    `camera_mode == "pscam"` AND `pscam_reworked_enabled` is True, with
    transparent fallback to `MediaPipePoseBackend` on any runtime/offline error.
    """
    cfg_dict = cfg or {}
    is_pscam = str(cfg_dict.get("camera_mode", "")).strip().lower() == "pscam"
    pscam_reworked = bool(cfg_dict.get("pscam_reworked_enabled", False))

    if is_pscam and pscam_reworked:
        try:
            from pose_backends.onnx_dml.backend import OnnxDirectMLPoseBackend

            return OnnxDirectMLPoseBackend(
                max_players=max_players,
                detection_confidence=detection_confidence,
                use_segmentation=use_segmentation,
                infer_quality_mode=infer_quality_mode,
                segmentation_mode=segmentation_mode,
                gpu_accelerator=gpu_accelerator,
                allow_download=bool(cfg_dict.get("pscam_reworked_allow_download", True)),
            )
        except Exception as exc:
            print(
                f"[PSCAM-REWORKED] GPU backend unavailable ({exc}); "
                "falling back cleanly to MediaPipe Pose Landmarker."
            )

    from pose_backends.mediapipe.backend import MediaPipePoseBackend

    return MediaPipePoseBackend(
        model_path=model_path,
        model_variant=model_variant,
        max_players=max_players,
        detection_confidence=detection_confidence,
        use_segmentation=use_segmentation,
        infer_quality_mode=infer_quality_mode,
        segmentation_mode=segmentation_mode,
        gpu_acceleration_enabled=bool(cfg_dict.get("gpu_acceleration_enabled", False)),
        gpu_accelerator=gpu_accelerator,
    )


__all__ = ["create_pose_backend"]
