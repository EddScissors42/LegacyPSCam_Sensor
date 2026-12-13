"""
Isolated Google MediaPipe Pose Landmarker Backend.

This is the ONLY module in the entire repository allowed to import `mediapipe`.
Implements `skalitz.types.PoseBackend`, emitting backend-agnostic `RawPoseDetection`
instances so the Skalitz Tracking Engine has zero dependency on MediaPipe.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_backends.mediapipe.model_manager import ModelManager
from skalitz.logging_bridge import log_event
from skalitz.types import RawPoseDetection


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
    ) -> None:
        self.model_variant = ModelManager.normalize_variant(model_variant or "full")
        self.model_path = Path(model_path) if model_path else resolve_mediapipe_model_path(self.model_variant)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo do MediaPipe não encontrado: {self.model_path}")

        self.max_players = max(1, min(2, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self.gpu_acceleration_enabled = bool(gpu_acceleration_enabled)
        self._gpu_accelerator = gpu_accelerator
        self.detector: Optional[Any] = None
        self._init_detector()

    def _init_detector(self) -> None:
        if self.max_players >= 2:
            det_c = max(0.35, min(0.55, float(self.detection_confidence) * 0.85))
            pres_c = max(0.25, min(0.45, det_c * 0.72))
            track_c = max(0.20, min(0.38, det_c * 0.58))
            detector_num_poses = 3
        else:
            det_c = max(0.50, min(0.72, float(self.detection_confidence)))
            pres_c = max(0.50, min(0.68, det_c))
            track_c = max(0.50, min(0.65, det_c))
            detector_num_poses = 1

        use_neural_seg = bool(self.use_segmentation and self.segmentation_mode != "fast")
        delegate_label = "CPU"
        self.detector = None

        if self.gpu_acceleration_enabled and hasattr(python.BaseOptions, "Delegate"):
            try:
                gpu_base = python.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=python.BaseOptions.Delegate.GPU,
                )
                gpu_opts = vision.PoseLandmarkerOptions(
                    base_options=gpu_base,
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=detector_num_poses,
                    min_pose_detection_confidence=det_c,
                    min_pose_presence_confidence=pres_c,
                    min_tracking_confidence=track_c,
                    output_segmentation_masks=use_neural_seg,
                )
                self.detector = vision.PoseLandmarker.create_from_options(gpu_opts)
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
                self.detector = None

        if self.detector is None:
            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=detector_num_poses,
                min_pose_detection_confidence=det_c,
                min_pose_presence_confidence=pres_c,
                min_tracking_confidence=track_c,
                output_segmentation_masks=use_neural_seg,
            )
            self.detector = vision.PoseLandmarker.create_from_options(options)

        print(
            f"[TRACKER] MediaPipe Pose Landmarker ({self.model_variant}, {delegate_label}) initialized "
            f"(model={self.model_path.name}, num_poses={detector_num_poses}, det={det_c:.2f}, "
            f"pres={pres_c:.2f}, track={track_c:.2f}, infer={self.infer_quality_mode}, "
            f"seg={self.segmentation_mode})."
        )

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        if self.detector is None:
            return []
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self.detector.detect_for_video(mp_image, int(timestamp_ms))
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
        self.max_players = max(1, min(2, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self.gpu_acceleration_enabled = bool(gpu_acceleration_enabled)
        self._init_detector()

    def close(self) -> None:
        if self.detector is not None:
            try:
                self.detector.close()
                print("[TRACKER] MediaPipe Pose Landmarker terminated.")
            except Exception:
                pass
            self.detector = None


__all__ = [
    "MediaPipePoseBackend",
    "resolve_mediapipe_model_path",
    "DEFAULT_MODEL_PATH",
]
