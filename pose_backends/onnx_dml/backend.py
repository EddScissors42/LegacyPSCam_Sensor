"""
Experimental GPU Neural Pose Backend for PlayStation 4 Camera — Reworked.

Implements `skalitz.types.PoseBackend` using:
  - RTMPose-m Halpe-26 (SimCC 256x192 sub-pixel coordinate classification)
  - YOLOX-tiny (HumanArt 416x416) for acquisition / 2P refresh
  - 0 ms Temporal Bounding-Box Tracking in 1P locked state
  - Exact Halpe-26 -> MediaPipe 33-landmark projection + PS4 FOV perspective world estimates
    (further refined into true 3D metric coordinates by `StereoDepthEngine`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np

from skalitz.types import RawPoseDetection
from .model_manager import PSCamReworkedModelManager
from .runtime import OnnxGPUSession


# ImageNet BGR/RGB normalization used by MMPose RTMPose ONNX exports
_RTM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
_RTM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)


@dataclass
class _ReworkedLandmark:
    """Lightweight MediaPipe-compatible landmark object (.x, .y, .z, .visibility, .presence)."""
    x: float
    y: float
    z: float
    visibility: float = 1.0
    presence: float = 1.0


def decode_simcc_keypoints(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    *,
    simcc_split_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decodes RTMPose SimCC 1D classification vectors into sub-pixel (K, 2) coordinates
    in crop-input space (192x256) and per-keypoint confidence scores (K,).
    Applies 3-bin local weighted refinement around each argmax peak for smooth sub-pixel wrists.
    """
    sx = np.asarray(simcc_x, dtype=np.float32)
    sy = np.asarray(simcc_y, dtype=np.float32)
    if sx.ndim == 3:
        sx = sx[0]
    if sy.ndim == 3:
        sy = sy[0]

    num_kpts, wx = sx.shape
    _, wy = sy.shape

    x_idx = np.argmax(sx, axis=1)
    y_idx = np.argmax(sy, axis=1)

    max_x = sx[np.arange(num_kpts), x_idx]
    max_y = sy[np.arange(num_kpts), y_idx]
    # Convert SimCC logit/peak score to calibrated [0..1] confidence
    raw_score = 0.5 * (max_x + max_y)
    # RTMPose SimCC outputs peak magnitudes around ~0..8 (unnormalized) or ~0..1 (normalized)
    if float(np.max(raw_score)) > 1.2:
        scores = np.clip(raw_score / 6.0, 0.0, 1.0)
    else:
        scores = np.clip(raw_score, 0.0, 1.0)

    # Sub-pixel parabolic/weighted refinement across [idx-1, idx, idx+1]
    x_sub = x_idx.astype(np.float32)
    y_sub = y_idx.astype(np.float32)
    for k in range(num_kpts):
        ix = int(x_idx[k])
        if 0 < ix < wx - 1:
            w0, w1, w2 = max(0.0, float(sx[k, ix - 1])), max(0.0, float(sx[k, ix])), max(0.0, float(sx[k, ix + 1]))
            denom = w0 + w1 + w2
            if denom > 1e-6:
                x_sub[k] = float(ix) + (w2 - w0) / denom
        iy = int(y_idx[k])
        if 0 < iy < wy - 1:
            w0, w1, w2 = max(0.0, float(sy[k, iy - 1])), max(0.0, float(sy[k, iy])), max(0.0, float(sy[k, iy + 1]))
            denom = w0 + w1 + w2
            if denom > 1e-6:
                y_sub[k] = float(iy) + (w2 - w0) / denom

    coords = np.stack([x_sub / float(simcc_split_ratio), y_sub / float(simcc_split_ratio)], axis=1)
    return coords, scores.astype(np.float32)


def _compute_affine_crop(
    image_rgb: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    input_w: int = 192,
    input_h: int = 256,
    padding: float = 1.25,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """
    Extracts an aspect-preserving letterboxed crop around `bbox_xyxy` resized to `(input_w, input_h)`.
    Returns `(crop_rgb, (crop_x0, crop_y0, crop_w, crop_h))` for exact inverse mapping.
    """
    h, w = image_rgb.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(16.0, (x1 - x0) * padding)
    bh = max(16.0, (y1 - y0) * padding)

    aspect = float(input_w) / float(input_h)
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect

    crop_x0 = cx - 0.5 * bw
    crop_y0 = cy - 0.5 * bh
    src_pts = np.array(
        [
            [crop_x0, crop_y0],
            [crop_x0 + bw, crop_y0],
            [crop_x0, crop_y0 + bh],
        ],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(input_w), 0.0],
            [0.0, float(input_h)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getAffineTransform(src_pts, dst_pts)
    crop = cv2.warpAffine(
        image_rgb,
        mat,
        (int(input_w), int(input_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return crop, (crop_x0, crop_y0, bw, bh)


def decode_yolox_person_boxes(
    output: np.ndarray,
    *,
    ratio: float,
    img_w: int,
    img_h: int,
    input_w: int = 416,
    input_h: int = 416,
    score_thr: float = 0.35,
    nms_thr: float = 0.45,
    max_boxes: int = 3,
) -> List[Tuple[float, float, float, float, float]]:
    """
    Decodes standard OpenMMLab YOLOX ONNX raw predictions into sorted person boxes
    `[(x0, y0, x1, y1, score), ...]`. Supports both raw grid outputs `(1, N, 5+C)`
    and post-processed `(1, N, 5)` outputs.
    """
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []

    num_cols = arr.shape[1]
    if num_cols == 5:
        # Already decoded boxes [x0, y0, x1, y1, score]
        boxes = arr[:, :4] / max(1e-6, ratio)
        scores = arr[:, 4]
    else:
        # Standard YOLOX raw stride grids (8, 16, 32)
        grids = []
        expanded_strides = []
        for stride in (8, 16, 32):
            gw = input_w // stride
            gh = input_h // stride
            xv, yv = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((1, grid.shape[1], 1), float(stride), dtype=np.float32))
        total_cells = sum(g.shape[1] for g in grids)
        if arr.shape[0] != total_cells:
            return []
        grid_cat = np.concatenate(grids, axis=1)[0]
        stride_cat = np.concatenate(expanded_strides, axis=1)[0]

        xy = (arr[:, :2] + grid_cat) * stride_cat
        wh = np.exp(np.clip(arr[:, 2:4], -10.0, 10.0)) * stride_cat
        obj = arr[:, 4]
        cls_person = arr[:, 5] if num_cols > 5 else np.ones_like(obj)
        scores = obj * cls_person

        x0 = (xy[:, 0] - 0.5 * wh[:, 0]) / max(1e-6, ratio)
        y0 = (xy[:, 1] - 0.5 * wh[:, 1]) / max(1e-6, ratio)
        x1 = (xy[:, 0] + 0.5 * wh[:, 0]) / max(1e-6, ratio)
        y1 = (xy[:, 1] + 0.5 * wh[:, 1]) / max(1e-6, ratio)
        boxes = np.stack([x0, y0, x1, y1], axis=1)

    keep_mask = scores >= float(score_thr)
    if not np.any(keep_mask):
        return []
    boxes = boxes[keep_mask]
    scores = scores[keep_mask]

    boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(img_w - 1))
    boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(img_h - 1))
    boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(img_w - 1))
    boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(img_h - 1))

    # NMS
    order = np.argsort(-scores)
    selected: List[Tuple[float, float, float, float, float]] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while order.size > 0 and len(selected) < max_boxes:
        i = int(order[0])
        b = boxes[i]
        if (b[2] - b[0]) >= 24.0 and (b[3] - b[1]) >= 36.0:
            selected.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(scores[i])))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[0], boxes[rest, 0])
        yy1 = np.maximum(b[1], boxes[rest, 1])
        xx2 = np.minimum(b[2], boxes[rest, 2])
        yy2 = np.minimum(b[3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[iou <= nms_thr]
    return selected


def map_halpe26_to_mediapipe33(
    kpts_xy: np.ndarray,
    scores: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[List[_ReworkedLandmark], List[_ReworkedLandmark]]:
    """
    Maps Halpe-26 (or COCO-17) pixel keypoints into exact 33 MediaPipe Pose landmarks
    `(norm_landmarks, world_landmarks)` consumed by `SkalitzTracker`.

    Halpe-26 layout:
      0:Nose, 1:LEye, 2:REye, 3:LEar, 4:REar,
      5:LSh, 6:RSh, 7:LElb, 8:RElb, 9:LWri, 10:RWri,
      11:LHip, 12:RHip, 13:LKne, 14:RKne, 15:LAnk, 16:RAnk,
      17:Head, 18:Neck, 19:HipCenter,
      20:LBigToe, 21:RBigToe, 22:LSmallToe, 23:RSmallToe, 24:LHeel, 25:RHeel
    """
    k_count = int(kpts_xy.shape[0])
    inv_w = 1.0 / max(1.0, float(img_w))
    inv_h = 1.0 / max(1.0, float(img_h))

    def get_kp(idx: int) -> Tuple[float, float, float]:
        if idx < k_count:
            return float(kpts_xy[idx, 0]), float(kpts_xy[idx, 1]), float(np.clip(scores[idx], 0.0, 1.0))
        return 0.0, 0.0, 0.0

    # Core direct Halpe-26 -> MediaPipe-33 mapping
    direct_map = {
        0: 0,    # NOSE
        2: 1,    # LEFT_EYE
        5: 2,    # RIGHT_EYE
        7: 3,    # LEFT_EAR
        8: 4,    # RIGHT_EAR
        11: 5,   # LEFT_SHOULDER
        12: 6,   # RIGHT_SHOULDER
        13: 7,   # LEFT_ELBOW
        14: 8,   # RIGHT_ELBOW
        15: 9,   # LEFT_WRIST
        16: 10,  # RIGHT_WRIST
        23: 11,  # LEFT_HIP
        24: 12,  # RIGHT_HIP
        25: 13,  # LEFT_KNEE
        26: 14,  # RIGHT_KNEE
        27: 15,  # LEFT_ANKLE
        28: 16,  # RIGHT_ANKLE
    }
    if k_count >= 26:
        direct_map[29] = 24  # LEFT_HEEL
        direct_map[30] = 25  # RIGHT_HEEL
        direct_map[31] = 20  # LEFT_FOOT_INDEX (BigToe)
        direct_map[32] = 21  # RIGHT_FOOT_INDEX (BigToe)

    px = [(0.0, 0.0, 0.0)] * 33
    for mp_idx, h_idx in direct_map.items():
        px[mp_idx] = get_kp(h_idx)

    # Secondary facial anchors (inner/outer eyes & mouth corners)
    nose = px[0]
    leye = px[2]
    reye = px[5]
    px[1] = (0.65 * leye[0] + 0.35 * nose[0], leye[1], min(leye[2], nose[2]))
    px[3] = (leye[0] + 0.25 * (leye[0] - nose[0]), leye[1], leye[2])
    px[4] = (0.65 * reye[0] + 0.35 * nose[0], reye[1], min(reye[2], nose[2]))
    px[6] = (reye[0] + 0.25 * (reye[0] - nose[0]), reye[1], reye[2])
    eye_dy = max(4.0, abs(nose[1] - 0.5 * (leye[1] + reye[1])))
    mouth_y = nose[1] + 0.75 * eye_dy
    mouth_dx = 0.45 * abs(leye[0] - reye[0])
    px[9] = (nose[0] + mouth_dx, mouth_y, nose[2] * 0.85)
    px[10] = (nose[0] - mouth_dx, mouth_y, nose[2] * 0.85)

    # Extrapolate hand tips (PINKY 17/18, INDEX 19/20, THUMB 21/22) along forearm vectors
    for elb_i, wri_i, pinky_i, idx_i, thumb_i in (
        (13, 15, 17, 19, 21),
        (14, 16, 18, 20, 22),
    ):
        ex, ey, ev = px[elb_i]
        wx, wy, wv = px[wri_i]
        dx = wx - ex
        dy = wy - ey
        fa_len = max(8.0, math.hypot(dx, dy))
        ux, uy = dx / fa_len, dy / fa_len
        px_v, py_v = -uy, ux
        hand_ext = fa_len * 0.28
        hand_w = fa_len * 0.08
        conf = min(ev, wv)
        px[idx_i] = (wx + ux * hand_ext + px_v * hand_w, wy + uy * hand_ext + py_v * hand_w, conf)
        px[pinky_i] = (wx + ux * (hand_ext * 0.88) - px_v * hand_w, wy + uy * (hand_ext * 0.88) - py_v * hand_w, conf)
        px[thumb_i] = (wx + ux * (hand_ext * 0.55) + px_v * (hand_w * 1.4), wy + uy * (hand_ext * 0.55) + py_v * (hand_w * 1.4), conf)

    # Fallback foot anchors if COCO-17 (no Halpe-26 feet)
    if k_count < 26:
        for kne_i, ank_i, heel_i, toe_i in ((25, 27, 29, 31), (26, 28, 30, 32)):
            kx, ky, kv = px[kne_i]
            ax, ay, av = px[ank_i]
            leg_len = max(10.0, math.hypot(ax - kx, ay - ky))
            conf = min(kv, av) * 0.8
            px[heel_i] = (ax, ay + leg_len * 0.08, conf)
            px[toe_i] = (ax + (leg_len * 0.12 if ank_i == 27 else -leg_len * 0.12), ay + leg_len * 0.12, conf)

    # Metric scale estimation from torso length (shoulders <-> hips ≈ 0.52 m)
    lsh, rsh = px[11], px[12]
    lhip, rhip = px[23], px[24]
    sh_cx, sh_cy = 0.5 * (lsh[0] + rsh[0]), 0.5 * (lsh[1] + rsh[1])
    hip_cx, hip_cy = 0.5 * (lhip[0] + rhip[0]), 0.5 * (lhip[1] + rhip[1])
    torso_px = max(24.0, math.hypot(sh_cx - hip_cx, sh_cy - hip_cy))
    meters_per_px = 0.52 / torso_px

    norm_lms: List[_ReworkedLandmark] = []
    world_lms: List[_ReworkedLandmark] = []
    for x, y, c in px:
        nx = float(np.clip(x * inv_w, 0.0, 1.0))
        ny = float(np.clip(y * inv_h, 0.0, 1.0))
        wx = (x - hip_cx) * meters_per_px
        wy = (y - hip_cy) * meters_per_px
        # Initial neutral Z (refined directly to real metric depth by PS4 StereoDepthEngine)
        wz = 0.0
        norm_lms.append(_ReworkedLandmark(x=nx, y=ny, z=wz, visibility=c, presence=c))
        world_lms.append(_ReworkedLandmark(x=wx, y=wy, z=wz, visibility=c, presence=c))

    return norm_lms, world_lms


class OnnxDirectMLPoseBackend:
    """
    PlayStation Camera — Reworked GPU Pose Backend (`skalitz.types.PoseBackend`).
    Runs RTMPose-m Halpe-26 (SimCC) + YOLOX-tiny on DirectML (or OpenCV OpenCL FP16 fallback).
    """

    name: str = "onnx_directml"
    model_variant: str = "rtmpose_m_halpe26"

    def __init__(
        self,
        *,
        max_players: int = 1,
        detection_confidence: float = 0.50,
        use_segmentation: bool = True,
        infer_quality_mode: str = "auto",
        segmentation_mode: str = "fast",
        gpu_accelerator: Any = None,
        cache_dir: Optional[Path] = None,
        allow_download: bool = True,
    ) -> None:
        self.max_players = max(1, min(2, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self._gpu_accelerator = gpu_accelerator
        self._cache_dir = cache_dir
        self._allow_download = bool(allow_download)

        self._pose_sess: Optional[OnnxGPUSession] = None
        self._det_sess: Optional[OnnxGPUSession] = None
        self._tracked_bboxes: List[Tuple[float, float, float, float]] = []
        self._frame_counter: int = 0
        self.provider_id: str = "onnx_cpu"
        self.model_path: Optional[Path] = None
        self.detector = self

        self._init_sessions()

    def _init_sessions(self) -> None:
        pose_path, det_path = PSCamReworkedModelManager.ensure_all_models(
            cache_dir=self._cache_dir,
            allow_download=self._allow_download,
        )
        if pose_path is None:
            raise RuntimeError("RTMPose-m Halpe-26 ONNX model unavailable.")
        self.model_path = pose_path
        self._pose_sess = OnnxGPUSession(pose_path, prefer_directml=True)
        self.provider_id = self._pose_sess.provider_id
        self.name = self.provider_id

        if det_path is not None:
            try:
                self._det_sess = OnnxGPUSession(det_path, prefer_directml=True)
            except Exception as exc:
                print(f"[PSCAM-REWORKED] YOLOX-tiny init warning (falling back to full-frame crop): {exc}")
                self._det_sess = None

        if self._gpu_accelerator is not None and hasattr(self._gpu_accelerator, "record_neural_backend"):
            self._gpu_accelerator.record_neural_backend(
                self.provider_id,
                f"PlayStation Camera — Reworked ({self.provider_id}, RTMPose-m Halpe-26)",
            )
        print(
            f"[PSCAM-REWORKED] GPU Pose Engine initialized "
            f"(provider={self.provider_id}, pose={pose_path.name}, det={'yolox_tiny' if self._det_sess else 'temporal'}, "
            f"max_players={self.max_players})."
        )

    def _detect_person_bboxes(self, image_rgb: np.ndarray) -> List[Tuple[float, float, float, float]]:
        h, w = image_rgb.shape[:2]
        if self._det_sess is None:
            # Fallback generous person box(es) when YOLOX isn't loaded
            if self.max_players >= 2:
                return [
                    (w * 0.04, h * 0.04, w * 0.54, h * 0.98),
                    (w * 0.46, h * 0.04, w * 0.96, h * 0.98),
                ]
            return [(w * 0.12, h * 0.04, w * 0.88, h * 0.98)]

        in_w, in_h = 416, 416
        ratio = min(float(in_w) / max(1.0, float(w)), float(in_h) / max(1.0, float(h)))
        rw = max(1, int(round(w * ratio)))
        rh = max(1, int(round(h * ratio)))
        resized = cv2.resize(image_rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        padded[:rh, :rw] = resized
        # YOLOX HumanArt ONNX expects BGR float32 (1, 3, H, W)
        bgr = padded[:, :, ::-1].astype(np.float32)
        blob = np.transpose(bgr, (2, 0, 1))[None, ...]
        try:
            outs = self._det_sess.run(blob)
        except Exception as exc:
            # OpenCV 5.0 DNN can raise `cv::dnn::gather: indices out of range` on dynamic NMS graphs
            print(f"[PSCAM-REWORKED] YOLOX detector runtime error (using safe zone fallback): {exc}")
            if "gather" in str(exc).lower():
                try:
                    self._det_sess.close()
                except Exception:
                    pass
                self._det_sess = None
            if self._tracked_bboxes:
                return list(self._tracked_bboxes)
            if self.max_players >= 2:
                return [
                    (w * 0.04, h * 0.04, w * 0.54, h * 0.98),
                    (w * 0.46, h * 0.04, w * 0.96, h * 0.98),
                ]
            return [(w * 0.12, h * 0.04, w * 0.88, h * 0.98)]
        if not outs:
            return []
        boxes = decode_yolox_person_boxes(
            outs[0],
            ratio=ratio,
            img_w=w,
            img_h=h,
            input_w=in_w,
            input_h=in_h,
            score_thr=max(0.28, self.detection_confidence * 0.70),
            max_boxes=max(2, self.max_players + 1),
        )
        return [(b[0], b[1], b[2], b[3]) for b in boxes]

    @staticmethod
    def _bbox_from_keypoints(
        kpts_xy: np.ndarray, scores: np.ndarray, img_w: int, img_h: int
    ) -> Optional[Tuple[float, float, float, float]]:
        good = scores >= 0.30
        if int(np.count_nonzero(good)) < 5:
            return None
        xs = kpts_xy[good, 0]
        ys = kpts_xy[good, 1]
        x0 = max(0.0, float(np.min(xs)))
        y0 = max(0.0, float(np.min(ys)))
        x1 = min(float(img_w - 1), float(np.max(xs)))
        y1 = min(float(img_h - 1), float(np.max(ys)))
        if (x1 - x0) < 20.0 or (y1 - y0) < 30.0:
            return None
        return (x0, y0, x1, y1)

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        _ = timestamp_ms
        if self._pose_sess is None or image_rgb is None or image_rgb.size == 0:
            return []

        h, w = image_rgb.shape[:2]
        self._frame_counter += 1

        # Zero-cost temporal bbox tracking in 1P locked state; run YOLOX on acquisition or periodically in 2P
        need_det = (
            not self._tracked_bboxes
            or (self.max_players >= 2 and (self._frame_counter % 12 == 0 or len(self._tracked_bboxes) < 2))
        )
        if need_det:
            bboxes = self._detect_person_bboxes(image_rgb)
            if not bboxes and self._tracked_bboxes:
                bboxes = self._tracked_bboxes
        else:
            bboxes = self._tracked_bboxes

        if not bboxes:
            self._tracked_bboxes = []
            return []

        detections: List[RawPoseDetection] = []
        next_bboxes: List[Tuple[float, float, float, float]] = []
        limit = 1 if self.max_players == 1 else min(3, len(bboxes))

        for bbox in bboxes[:limit]:
            crop_rgb, (cx0, cy0, cw, ch) = _compute_affine_crop(image_rgb, bbox, input_w=192, input_h=256, padding=1.28)
            norm_img = (crop_rgb.astype(np.float32) - _RTM_MEAN) / _RTM_STD
            blob = np.transpose(norm_img, (2, 0, 1))[None, ...]

            outs = self._pose_sess.run(blob)
            if len(outs) < 2:
                continue
            coords_crop, scores = decode_simcc_keypoints(outs[0], outs[1], simcc_split_ratio=2.0)

            # Map crop-space (192x256) back to full-frame pixel coordinates
            kpts_xy = np.empty_like(coords_crop)
            kpts_xy[:, 0] = cx0 + (coords_crop[:, 0] / 192.0) * cw
            kpts_xy[:, 1] = cy0 + (coords_crop[:, 1] / 256.0) * ch

            # Require minimum core torso visibility
            core_scores = scores[[5, 6, 11, 12]] if scores.shape[0] > 12 else scores
            if float(np.mean(core_scores)) < max(0.20, self.detection_confidence * 0.45):
                continue

            norm_lms, world_lms = map_halpe26_to_mediapipe33(kpts_xy, scores, w, h)
            detections.append(
                RawPoseDetection(
                    world_landmarks=world_lms,
                    norm_landmarks=norm_lms,
                    segmentation_mask=None,
                )
            )
            tb = self._bbox_from_keypoints(kpts_xy, scores, w, h)
            if tb is not None:
                next_bboxes.append(tb)

        self._tracked_bboxes = next_bboxes
        return detections

    def reconfigure(
        self,
        *,
        max_players: int,
        detection_confidence: float,
        use_segmentation: bool,
        infer_quality_mode: str = "auto",
        segmentation_mode: str = "fast",
        gpu_acceleration_enabled: bool = False,
    ) -> None:
        _ = gpu_acceleration_enabled
        self.max_players = max(1, min(2, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.use_segmentation = bool(use_segmentation)
        self.infer_quality_mode = str(infer_quality_mode)
        self.segmentation_mode = str(segmentation_mode)
        self._tracked_bboxes = []

    def close(self) -> None:
        if self._pose_sess is not None:
            self._pose_sess.close()
            self._pose_sess = None
        if self._det_sess is not None:
            self._det_sess.close()
            self._det_sess = None
        self._tracked_bboxes = []


__all__ = [
    "decode_simcc_keypoints",
    "decode_yolox_person_boxes",
    "map_halpe26_to_mediapipe33",
    "OnnxDirectMLPoseBackend",
]
