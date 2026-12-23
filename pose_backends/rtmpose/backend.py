"""
Experimental RTMPose pose backend (OpenMMLab RTMPose-s Halpe26 + YOLOX-tiny, ONNX on OpenCV DNN).

Runs on the OpenCV already required by the app (no new dependency). Top-down like MediaPipe's
own tracking: the detector runs only while someone is missing, on its own thread so the pose path
never waits for it; afterwards each person's box follows their previous keypoints, so a frame
costs one small pose network per player.

Output follows the MediaPipe 33-landmark layout the Skalitz engine expects:
- the 26 Halpe keypoints fill body, face and feet directly; eye corners, mouth and the three
  hand points are derived from them;
- RTMPose is 2D only. World landmarks (metres, origin between the hips, y down) are scaled from
  the body's own bone lengths, and depth comes only from strong limb foreshortening (a limb much
  shorter than its known length points toward the camera). Stereo depth on the PS4 Camera
  still applies on top, in the engine;
- no neural segmentation mask: the engine draws its anatomical mask instead.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pose_backends.rtmpose import model_manager
from skalitz.logging_bridge import log_event, log_throttled
from skalitz.types import RawPoseDetection

_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
_STD = np.array([58.395, 57.12, 57.375], np.float32)
_POSE_W, _POSE_H = 192, 256
_SIMCC_SPLIT = 2.0
_DET_SIZE = 416

# Halpe26 indices
(H_NOSE, H_LEYE, H_REYE, H_LEAR, H_REAR, H_LSHO, H_RSHO, H_LELB, H_RELB, H_LWRI, H_RWRI, H_LHIP, H_RHIP,
 H_LKNE, H_RKNE, H_LANK, H_RANK, H_HEAD, H_NECK, H_HIP, H_LBTOE, H_RBTOE, H_LSTOE, H_RSTOE, H_LHEEL, H_RHEEL) = range(26)

# MediaPipe index <- Halpe index, for the points that exist in both
_DIRECT = {
    0: H_NOSE, 2: H_LEYE, 5: H_REYE, 7: H_LEAR, 8: H_REAR, 11: H_LSHO, 12: H_RSHO, 13: H_LELB, 14: H_RELB,
    15: H_LWRI, 16: H_RWRI, 23: H_LHIP, 24: H_RHIP, 25: H_LKNE, 26: H_RKNE, 27: H_LANK, 28: H_RANK,
    29: H_LHEEL, 30: H_RHEEL,
}

# Adult bone lengths in metres (parent, child, length); scale and foreshortening come from these
_BONES: Tuple[Tuple[int, int, float], ...] = (
    (H_LSHO, H_LELB, 0.29), (H_RSHO, H_RELB, 0.29), (H_LELB, H_LWRI, 0.25), (H_RELB, H_RWRI, 0.25),
    (H_LHIP, H_LKNE, 0.43), (H_RHIP, H_RKNE, 0.43), (H_LKNE, H_LANK, 0.42), (H_RKNE, H_RANK, 0.42),
)
_SCALE_REFS: Tuple[Tuple[int, int, float], ...] = _BONES + (
    (H_LSHO, H_RSHO, 0.36), (H_LHIP, H_RHIP, 0.26), (H_NECK, H_HIP, 0.50),
)


class _Landmark:
    """Minimal landmark with the attributes the engine reads from MediaPipe landmarks."""

    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float, visibility: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.visibility = float(visibility)
        self.presence = float(visibility)


def _load_net(path: Path):
    engine = getattr(getattr(cv2, "dnn", None), "ENGINE_AUTO", None)
    net = cv2.dnn.readNetFromONNX(str(path), engine=engine) if engine is not None else cv2.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def halpe26_to_mediapipe33(kp: np.ndarray) -> np.ndarray:
    """(26, 3) [u, v, score] in pixels -> (33, 3) in the MediaPipe layout (derived points included)."""
    out = np.zeros((33, 3), np.float32)
    for mp_i, h_i in _DIRECT.items():
        out[mp_i] = kp[h_i]
    for eye, inner, outer, other in ((H_LEYE, 1, 3, H_REYE), (H_REYE, 4, 6, H_LEYE)):
        axis = kp[eye, :2] - kp[other, :2]
        out[inner, :2] = kp[eye, :2] - 0.25 * axis
        out[outer, :2] = kp[eye, :2] + 0.25 * axis
        out[inner, 2] = out[outer, 2] = kp[eye, 2]
    sho_mid = (kp[H_LSHO, :2] + kp[H_RSHO, :2]) / 2.0
    mouth_c = kp[H_NOSE, :2] + 0.22 * (sho_mid - kp[H_NOSE, :2])
    eye_axis = kp[H_LEYE, :2] - kp[H_REYE, :2]
    out[9, :2], out[10, :2] = mouth_c + 0.3 * eye_axis, mouth_c - 0.3 * eye_axis
    out[9, 2] = out[10, 2] = kp[H_NOSE, 2] * 0.9
    # Hands: pinky / index / thumb continue the forearm
    for wri, elb, pinky, index, thumb in ((H_LWRI, H_LELB, 17, 19, 21), (H_RWRI, H_RELB, 18, 20, 22)):
        fore = kp[wri, :2] - kp[elb, :2]
        side = np.array([-fore[1], fore[0]], np.float32) * 0.06
        tip = kp[wri, :2] + 0.18 * fore
        out[index, :2] = tip + side
        out[pinky, :2] = tip - side
        out[thumb, :2] = kp[wri, :2] + 0.10 * fore + 2.0 * side
        out[index, 2] = out[pinky, 2] = out[thumb, 2] = kp[wri, 2] * 0.85
    for idx, big, small in ((31, H_LBTOE, H_LSTOE), (32, H_RBTOE, H_RSTOE)):
        out[idx, :2] = (kp[big, :2] + kp[small, :2]) / 2.0
        out[idx, 2] = min(kp[big, 2], kp[small, 2])
    return out


class _PersonTrack:
    __slots__ = ("box", "px_per_m", "misses")

    def __init__(self, box: np.ndarray) -> None:
        self.box = box
        self.px_per_m: Optional[float] = None
        self.misses = 0


class RTMPosePoseBackend:
    """`PoseBackend` running RTMPose-s Halpe26 on OpenCV DNN (experimental)."""

    name = "rtmpose"
    supports_bgr_crops = False

    def __init__(
        self,
        *,
        models_dir: Optional[Path] = None,
        max_players: int = 1,
        detection_confidence: float = 0.50,
        redetect_interval: int = 15,
    ) -> None:
        self.model_variant = "rtmpose-s-halpe26"
        d = models_dir or model_manager.get_rtmpose_dir()
        self.model_path = model_manager.model_path("pose", d)
        self._det = _load_net(model_manager.model_path("detector", d))
        self._pose = _load_net(self.model_path)
        self._det_out = self._det.getUnconnectedOutLayersNames()
        self._pose_out = self._pose.getUnconnectedOutLayersNames()
        self.max_players = max(1, min(4, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        self.redetect_interval = max(1, int(redetect_interval))
        self._tracks: List[_PersonTrack] = []
        self._frames_since_det = 10 ** 6
        self._det_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RTMPoseDetector")
        self._det_future: Optional[Future] = None
        self.frames_detector = 0
        self.frames_pose = 0
        log_event(
            "INFO", "TRACKING",
            f"RTMPose backend ready (RTMPose-s Halpe26 + YOLOX-tiny on OpenCV DNN, {cv2.getNumThreads()} OpenCV threads)",
        )

    # ------------------------------------------------------------------ protocol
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
        self.max_players = max(1, min(4, int(max_players)))
        self.detection_confidence = float(detection_confidence)
        del self._tracks[self.max_players:]

    def close(self) -> None:
        self._tracks.clear()
        self._det_pool.shutdown(wait=True, cancel_futures=True)
        self._det_future = None
        self._det = None
        self._pose = None

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        if self._pose is None or image_rgb is None or image_rgb.size == 0:
            return []
        h, w = image_rgb.shape[:2]
        fut = self._det_future
        if fut is not None and fut.done():
            self._det_future = None
            try:
                self._merge_boxes(fut.result(), w, h)
            except Exception as exc:
                log_throttled("rtmpose_det", "WARN", "TRACKING", f"RTMPose person detector failed: {exc}", interval_s=10.0)
        self._frames_since_det += 1
        if (
            self._det_future is None
            and len(self._tracks) < self.max_players
            and self._frames_since_det >= (1 if not self._tracks else self.redetect_interval)
        ):
            self._frames_since_det = 0
            self._det_future = self._det_pool.submit(self._detect_boxes, image_rgb.copy())
        out: List[RawPoseDetection] = []
        kept: List[_PersonTrack] = []
        for tr in self._tracks:
            kp = self._run_pose(image_rgb, tr.box)
            self.frames_pose += 1
            good = kp[:, 2] > 0.3
            if good.sum() < 6 or float(np.mean(kp[[H_LSHO, H_RSHO, H_LHIP, H_RHIP], 2])) < 0.25:
                tr.misses += 1
                if tr.misses < 2:
                    kept.append(tr)
                continue
            tr.misses = 0
            tr.box = self._box_from_keypoints(kp, w, h)
            kept.append(tr)
            out.append(self._to_detection(kp, tr, w, h))
        self._tracks = self._dedupe(kept)
        return out

    # ------------------------------------------------------------------ internals
    def _detect_boxes(self, image_rgb: np.ndarray) -> List[np.ndarray]:
        """Runs on the detector thread: person boxes (x1, y1, x2, y2) in image pixels, largest first."""
        self.frames_detector += 1
        h, w = image_rgb.shape[:2]
        r = min(_DET_SIZE / h, _DET_SIZE / w)
        pad = np.full((_DET_SIZE, _DET_SIZE, 3), 114, np.uint8)
        rs = cv2.resize(image_rgb, (max(1, int(w * r)), max(1, int(h * r))))
        pad[: rs.shape[0], : rs.shape[1]] = cv2.cvtColor(rs, cv2.COLOR_RGB2BGR)
        self._det.setInput(cv2.dnn.blobFromImage(pad))
        raw_boxes, raw_scores = self._det.forward(self._det_out)
        person = raw_scores[0][:, 0]  # class 0 = person
        thr = max(0.30, min(0.9, self.detection_confidence * 0.8))
        sel = np.flatnonzero(person >= thr)
        boxes = []
        if sel.size:
            xyxy = raw_boxes[0][sel] / r
            xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
            keep = cv2.dnn.NMSBoxes(xywh, [float(person[i]) for i in sel], thr, 0.45)
            boxes = [xyxy[int(k)] for k in np.array(keep).reshape(-1)]
        boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        return boxes

    def _merge_boxes(self, boxes: Sequence[np.ndarray], w: int, h: int) -> None:
        for b in boxes:
            if len(self._tracks) >= self.max_players:
                break
            b = np.clip(b, [0, 0, 0, 0], [w, h, w, h]).astype(np.float32)
            if (b[2] - b[0]) < 0.04 * w or (b[3] - b[1]) < 0.15 * h:
                continue
            if all(_iou(b, t.box) < 0.4 for t in self._tracks):
                self._tracks.append(_PersonTrack(b))

    def _run_pose(self, image_rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = [float(v) for v in box]
        c = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], np.float32)
        bw, bh = max(2.0, (x2 - x1) * 1.25), max(2.0, (y2 - y1) * 1.25)
        if bw / bh > _POSE_W / _POSE_H:
            bh = bw * _POSE_H / _POSE_W
        else:
            bw = bh * _POSE_W / _POSE_H
        src = np.array([c, c + [0.0, -bh / 2.0], c + [-bw / 2.0, -bh / 2.0]], np.float32)
        dst = np.array([[_POSE_W / 2.0, _POSE_H / 2.0], [_POSE_W / 2.0, 0.0], [0.0, 0.0]], np.float32)
        crop = cv2.warpAffine(image_rgb, cv2.getAffineTransform(src, dst), (_POSE_W, _POSE_H), flags=cv2.INTER_LINEAR)
        x = ((crop.astype(np.float32) - _MEAN) / _STD).transpose(2, 0, 1)[None]
        self._pose.setInput(np.ascontiguousarray(x))
        sx, sy = self._pose.forward(self._pose_out)
        sx, sy = sx[0], sy[0]
        u = sx.argmax(1) / _SIMCC_SPLIT
        v = sy.argmax(1) / _SIMCC_SPLIT
        score = np.clip(np.minimum(sx.max(1), sy.max(1)), 0.0, 1.0)
        kp = np.empty((sx.shape[0], 3), np.float32)
        kp[:, 0] = u / _POSE_W * bw + c[0] - bw / 2.0
        kp[:, 1] = v / _POSE_H * bh + c[1] - bh / 2.0
        kp[:, 2] = score
        return kp

    @staticmethod
    def _box_from_keypoints(kp: np.ndarray, w: int, h: int) -> np.ndarray:
        pts = kp[kp[:, 2] > 0.3, :2]
        x1, y1 = pts.min(0)
        x2, y2 = pts.max(0)
        mx, my = (x2 - x1) * 0.10, (y2 - y1) * 0.08
        return np.array([max(0.0, x1 - mx), max(0.0, y1 - my * 1.6), min(float(w), x2 + mx), min(float(h), y2 + my)], np.float32)

    @staticmethod
    def _dedupe(tracks: Sequence[_PersonTrack]) -> List[_PersonTrack]:
        kept: List[_PersonTrack] = []
        for t in tracks:
            if all(_iou(t.box, k.box) < 0.6 for k in kept):
                kept.append(t)
        return kept

    def _to_detection(self, kp: np.ndarray, tr: _PersonTrack, w: int, h: int) -> RawPoseDetection:
        # pixels per metre: projection only shortens bones, so the upper end of the ratios is the scale
        ratios = [
            float(np.hypot(*(kp[a, :2] - kp[b, :2]))) / m
            for a, b, m in _SCALE_REFS
            if kp[a, 2] > 0.4 and kp[b, 2] > 0.4
        ]
        if ratios:
            ppm = float(np.percentile(ratios, 80))
            tr.px_per_m = ppm if tr.px_per_m is None else 0.8 * tr.px_per_m + 0.2 * ppm
        ppm = max(1e-3, tr.px_per_m or 0.25 * h)

        mp33 = halpe26_to_mediapipe33(kp)
        z = np.zeros(26, np.float32)
        for a, b, length in _BONES:
            seen = float(np.hypot(*(kp[a, :2] - kp[b, :2]))) / ppm
            ratio = min(1.0, seen / length)
            # only strong foreshortening counts: noise in the scale must not push limbs forward
            if ratio < 0.75 and kp[a, 2] > 0.4 and kp[b, 2] > 0.4:
                z[b] = z[a] - length * float(np.sqrt(1.0 - ratio * ratio)) * (0.75 - ratio) / 0.75
            else:
                z[b] = z[a]
        z33 = np.zeros(33, np.float32)
        for mp_i, h_i in _DIRECT.items():
            z33[mp_i] = z[h_i]
        z33[[17, 19, 21]] = z[H_LWRI]
        z33[[18, 20, 22]] = z[H_RWRI]
        z33[31], z33[32] = z[H_LANK], z[H_RANK]

        hip_c = (kp[H_LHIP, :2] + kp[H_RHIP, :2]) / 2.0
        norm = [_Landmark(p[0] / w, p[1] / h, z33[i] * ppm / w, p[2]) for i, p in enumerate(mp33)]
        world = [
            _Landmark((p[0] - hip_c[0]) / ppm, (p[1] - hip_c[1]) / ppm, z33[i], p[2])
            for i, p in enumerate(mp33)
        ]
        return RawPoseDetection(world_landmarks=world, norm_landmarks=norm, segmentation_mask=None)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


__all__ = ["RTMPosePoseBackend", "halpe26_to_mediapipe33"]
