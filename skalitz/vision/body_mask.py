"""
Skalitz Tracking Engine — Anatomical Body Silhouette Mask & 2D Joint Projection.
Pure geometric utilities decoupled from MediaPipe runtime state so they can be
tested independently and reused across 1P/2P tracking pipelines at 60 FPS.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, List, Optional

import cv2
import numpy as np

from skalitz.kinematics.landmarks import (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_INDEX,
    RIGHT_INDEX,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
)

# Gives every builder (and every reset of one) its own key for the silhouette child process's state
_STATE_KEYS = itertools.count(1)

MORPH_KERNEL_SMALL = np.ones((3, 3), np.uint8)
MORPH_KERNEL_LARGE = np.ones((7, 7), np.uint8)


def extract_joints_2d(norm_lm, w: int, h: int) -> dict[int, tuple[float, float, float]]:
    """Extracts 2D pixel coordinates and confidence for the 20 measured Kinect v2 joints (keyed by JointType)."""

    def pt(idx: int) -> tuple[float, float, float]:
        lm = norm_lm[idx]
        vis = getattr(lm, "visibility", 1.0)
        pres = getattr(lm, "presence", 1.0)
        return (float(lm.x * w), float(lm.y * h), min(1.0, max(0.0, min(vis, pres))))

    hip_l = pt(LEFT_HIP)
    hip_r = pt(RIGHT_HIP)
    hip_c = ((hip_l[0] + hip_r[0]) * 0.5, (hip_l[1] + hip_r[1]) * 0.5, min(hip_l[2], hip_r[2]))

    sh_l = pt(LEFT_SHOULDER)
    sh_r = pt(RIGHT_SHOULDER)
    sh_c = ((sh_l[0] + sh_r[0]) * 0.5, (sh_l[1] + sh_r[1]) * 0.5, min(sh_l[2], sh_r[2]))

    spine = (hip_c[0] * 0.48 + sh_c[0] * 0.52, hip_c[1] * 0.48 + sh_c[1] * 0.52, min(hip_c[2], sh_c[2]))

    return {
        0: hip_c,
        1: spine,
        20: sh_c,  # SpineShoulder (Kinect v2 order key 20; the Neck is derived, never triangulated)
        3: pt(NOSE),
        4: sh_l,
        5: pt(LEFT_ELBOW),
        6: pt(LEFT_WRIST),
        7: pt(LEFT_INDEX),
        8: sh_r,
        9: pt(RIGHT_ELBOW),
        10: pt(RIGHT_WRIST),
        11: pt(RIGHT_INDEX),
        12: hip_l,
        13: pt(LEFT_KNEE),
        14: pt(LEFT_ANKLE),
        15: pt(LEFT_FOOT_INDEX),
        16: hip_r,
        17: pt(RIGHT_KNEE),
        18: pt(RIGHT_ANKLE),
        19: pt(RIGHT_FOOT_INDEX),
    }


def _draw_torso_polygon(mask: np.ndarray, ls, rs, lh, rh, width: int, height: int, scale_factor: float):
    """Fills torso polygon, synthesizing hips down to frame bottom for desk/partial framing."""
    if not (ls and rs):
        return
    sh_w = max(10.0 * scale_factor, math.hypot(rs[0] - ls[0], rs[1] - ls[1]))
    torso_h = int(sh_w * 1.45)
    bottom_y = min(height - 1, int(max(ls[1], rs[1]) + torso_h))

    if not lh or lh[1] >= height - 2:
        lh = (max(0, int(ls[0] - 0.10 * (rs[0] - ls[0]))), bottom_y)
    if not rh or rh[1] >= height - 2:
        rh = (min(width - 1, int(rs[0] + 0.10 * (rs[0] - ls[0]))), bottom_y)

    torso_pts = np.array([ls, rs, rh, lh], dtype=np.int32)
    cv2.fillConvexPoly(mask, torso_pts, 255)

    pad_x = max(8, int(15 * scale_factor))
    if bottom_y >= height - max(3, int(6 * scale_factor)):
        bot_poly = np.array(
            [lh, rh, (min(width - 1, rh[0] + pad_x), height - 1), (max(0, lh[0] - pad_x), height - 1)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(mask, bot_poly, 255)


def _draw_head_jaw_neck(mask: np.ndarray, ls, rs, pt, scale_factor: float):
    """Draws tilted cranial ellipse, jaw trapezoid, and neck connecting to mid-shoulder."""
    nose = pt(0)
    ear_l, ear_r = pt(7), pt(8)
    eye_l, eye_r = pt(2), pt(5)
    mouth_l, mouth_r = pt(9), pt(10)

    if ls and rs:
        shoulder_dist = max(10.0 * scale_factor, math.hypot(rs[0] - ls[0], rs[1] - ls[1]))
        mid_shoulder = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)

        ref_head = None
        if ear_l and ear_r:
            ref_head = ((ear_l[0] + ear_r[0]) // 2, (ear_l[1] + ear_r[1]) // 2)
        elif eye_l and eye_r:
            ref_head = ((eye_l[0] + eye_r[0]) // 2, (eye_l[1] + eye_r[1]) // 2)
        elif nose:
            ref_head = nose

        if ref_head:
            dx = ref_head[0] - mid_shoulder[0]
            dy = ref_head[1] - mid_shoulder[1]
            dist = math.hypot(dx, dy)
            if dist > 1e-3:
                ux, uy = dx / dist, dy / dist
            else:
                ux, uy = 0.0, -1.0
        else:
            ux, uy = 0.0, -1.0

        px, py = -uy, ux

        if ear_l and ear_r:
            cranial_center = ((ear_l[0] + ear_r[0]) // 2, (ear_l[1] + ear_r[1]) // 2)
        elif eye_l and eye_r:
            eye_mid = ((eye_l[0] + eye_r[0]) // 2, (eye_l[1] + eye_r[1]) // 2)
            cranial_center = (
                int(round(eye_mid[0] + ux * (shoulder_dist * 0.05))),
                int(round(eye_mid[1] + uy * (shoulder_dist * 0.05))),
            )
        elif nose:
            cranial_center = (
                int(round(nose[0] + ux * (shoulder_dist * 0.14))),
                int(round(nose[1] + uy * (shoulder_dist * 0.14))),
            )
        else:
            cranial_center = (
                int(round(mid_shoulder[0] + ux * (shoulder_dist * 0.45))),
                int(round(mid_shoulder[1] + uy * (shoulder_dist * 0.45))),
            )

        axis_x = max(5, int(shoulder_dist * 0.18))
        axis_y = max(7, int(shoulder_dist * 0.24))
        tilt_deg = math.degrees(math.atan2(uy, ux)) + 90.0

        cv2.ellipse(mask, cranial_center, (axis_x, axis_y), tilt_deg, 0, 360, 255, -1)

        if mouth_l and mouth_r:
            mid_mouth = ((mouth_l[0] + mouth_r[0]) // 2, (mouth_l[1] + mouth_r[1]) // 2)
            chin = (
                int(round(mid_mouth[0] - ux * (shoulder_dist * 0.05))),
                int(round(mid_mouth[1] - uy * (shoulder_dist * 0.05))),
            )
        elif nose:
            chin = (
                int(round(nose[0] - ux * (shoulder_dist * 0.12))),
                int(round(nose[1] - uy * (shoulder_dist * 0.12))),
            )
        else:
            chin = (
                int(round(cranial_center[0] - ux * (axis_y * 1.10))),
                int(round(cranial_center[1] - uy * (axis_y * 1.10))),
            )

        jaw_l = (
            int(round(cranial_center[0] - px * (axis_x * 0.85) - ux * (axis_y * 0.15))),
            int(round(cranial_center[1] - py * (axis_x * 0.85) - uy * (axis_y * 0.15))),
        )
        jaw_r = (
            int(round(cranial_center[0] + px * (axis_x * 0.85) - ux * (axis_y * 0.15))),
            int(round(cranial_center[1] + py * (axis_x * 0.85) - uy * (axis_y * 0.15))),
        )

        chin_w = max(3, int(axis_x * 0.35))
        chin_l = (int(round(chin[0] - px * chin_w)), int(round(chin[1] - py * chin_w)))
        chin_r = (int(round(chin[0] + px * chin_w)), int(round(chin[1] + py * chin_w)))

        jaw_poly = np.array([jaw_l, jaw_r, chin_r, chin_l], dtype=np.int32)
        cv2.fillConvexPoly(mask, jaw_poly, 255)

        neck_top = (
            int(round(chin[0] + ux * (axis_y * 0.20))),
            int(round(chin[1] + uy * (axis_y * 0.20))),
        )
        neck_thick = max(4, int(shoulder_dist * 0.15))
        cv2.line(mask, mid_shoulder, neck_top, 255, neck_thick, cv2.LINE_AA)
    elif nose:
        r = max(7, int(20.0 * scale_factor))
        cran_y = max(0, int(nose[1] - r * 0.4))
        cv2.ellipse(mask, (nose[0], cran_y), (int(r * 0.8), r), 0, 0, 360, 255, -1)


def _draw_limb_capsules(mask: np.ndarray, ls, rs, pt, scale_factor: float):
    """Draws proportional anatomical limb capsules for arms, hands, thighs, calves, and feet."""
    if ls and rs:
        sh_w = max(10.0 * scale_factor, math.hypot(rs[0] - ls[0], rs[1] - ls[1]))
        thick_arm = max(6, int(sh_w * 0.22))
        thick_forearm = max(5, int(sh_w * 0.18))
        thick_hand = max(4, int(sh_w * 0.15))
        thick_thigh = max(8, int(sh_w * 0.28))
        thick_calf = max(7, int(sh_w * 0.22))
        thick_foot = max(6, int(sh_w * 0.18))
    else:
        thick_arm = max(8, int(18 * scale_factor))
        thick_forearm = max(6, int(14 * scale_factor))
        thick_hand = max(5, int(12 * scale_factor))
        thick_thigh = max(10, int(22 * scale_factor))
        thick_calf = max(8, int(18 * scale_factor))
        thick_foot = max(6, int(14 * scale_factor))

    limbs = (
        (11, 13, thick_arm),
        (13, 15, thick_forearm),
        (15, 19, thick_hand),
        (12, 14, thick_arm),
        (14, 16, thick_forearm),
        (16, 20, thick_hand),
        (23, 25, thick_thigh),
        (25, 27, thick_calf),
        (27, 31, thick_foot),
        (24, 26, thick_thigh),
        (26, 28, thick_calf),
        (28, 32, thick_foot),
    )

    for idx_a, idx_b, thick in limbs:
        pa, pb = pt(idx_a), pt(idx_b)
        if pa and pb:
            cv2.line(mask, pa, pb, 255, thick, cv2.LINE_AA)
            cv2.circle(mask, pa, max(2, thick // 2), 255, -1)
            cv2.circle(mask, pb, max(2, thick // 2), 255, -1)


def build_body_mask(norm_landmarks, width: int, height: int) -> np.ndarray:
    """
    Builds an anatomical silhouette mask from 33 MediaPipe pose landmarks.
    Connects torso polygon, head circle, neck, and limb capsules.
    Resilient to partial body / desk framing by synthesizing torso down to bottom frame.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    scale_factor = min(width, height) / 480.0

    def pt(idx: int):
        if idx < len(norm_landmarks):
            lm = norm_landmarks[idx]
            vis = float(getattr(lm, "visibility", 1.0))
            pres = float(getattr(lm, "presence", 1.0))
            lx = float(lm.x)
            ly = float(lm.y)
            if (
                math.isfinite(vis)
                and math.isfinite(pres)
                and math.isfinite(lx)
                and math.isfinite(ly)
                and min(vis, pres) >= 0.15
            ):
                return (int(round(lx * width)), int(round(ly * height)))
        return None

    ls, rs = pt(11), pt(12)
    lh, rh = pt(23), pt(24)

    _draw_torso_polygon(mask, ls, rs, lh, rh, width, height, scale_factor)
    _draw_head_jaw_neck(mask, ls, rs, pt, scale_factor)
    _draw_limb_capsules(mask, ls, rs, pt, scale_factor)

    # Smooth and fuse into a continuous player contour
    kernel = MORPH_KERNEL_SMALL if width <= 360 else MORPH_KERNEL_LARGE
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


# Native Kinect v2 / Durango IBodyIndexFrame aspect ratio (512 x 424)
KINECT_V2_BODY_INDEX_ASPECT = 512.0 / 424.0  # ~1.207547


def project_mask_to_kinect_v2_aspect(
    mask: np.ndarray,
    src_aspect: float,
    dst_buf: np.ndarray | None = None,
) -> np.ndarray:
    """
    Corrects horizontal aspect-ratio squeezing when a wide camera (e.g. PS4 Camera 16:10 = 1.60,
    or 16:9 webcam = 1.78) is mapped through a 320x240 IPC mask into Kinect v2's 512x424
    (`1.2075:1`) IBodyIndexFrame.

    Without this projection, a 16:10 camera is horizontally compressed by ~24.5% (and 16:9 by
    ~32%), making dancers appear unnaturally thin in Just Dance's silhouette HUD.

    Uses a fixed centred crop, like the fixed field of view of a real Kinect: the window never
    follows the dancer or widens with the body, so the in-game silhouette never pans or zooms when
    the dancer moves to a side or goes to the floor. Body parts outside the central window leave the
    silhouette (the skeleton still uses the full camera image).
    """
    if mask is None or mask.ndim != 2:
        return mask
    mh, mw = mask.shape[:2]
    if mw < 16 or mh < 16 or not math.isfinite(src_aspect) or src_aspect <= (KINECT_V2_BODY_INDEX_ASPECT + 0.02):
        return mask

    keep_ratio = KINECT_V2_BODY_INDEX_ASPECT / float(src_aspect)
    target_w = max(32, min(mw, int(round(mw * keep_ratio))))
    if target_w >= mw - 2:
        return mask

    x0 = (mw - target_w) // 2
    x1 = x0 + target_w

    cropped = mask[:, x0:x1]
    if dst_buf is not None and dst_buf.shape == (mh, mw) and dst_buf.dtype == mask.dtype:
        cv2.resize(cropped, (mw, mh), dst=dst_buf, interpolation=cv2.INTER_NEAREST)
        return dst_buf
    return cv2.resize(cropped, (mw, mh), interpolation=cv2.INTER_NEAREST)


class SilhouetteMaskBuilder:
    """
    One dancer's 320x240 silhouette from MediaPipe's segmentation probability map: "geometric" (anatomical
    capsules only), "fast" (80x60 retro pixel blocks) or "accurate" (full-detail cutout). Holds that dancer's
    temporal probability EMA, so each tracked slot (and the silhouette child process, per slot) owns one.
    `state_key` names that EMA for the child process: it moves with the builder (a re-ID swap swaps the
    builders) and changes on `reset`, so the child's copy of the EMA always follows this one.
    """
    _ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    _ELLIPSE_15X15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    # (dy, dx) offsets of the 9x9 patch searched around each landmark for its silhouette component
    _PATCH_OFFS = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), indexing="ij"), axis=-1).reshape(-1, 2)
    FAST_MASK_W = 80
    FAST_MASK_H = 60

    def __init__(self) -> None:
        self._seg_prob_ema: Optional[np.ndarray] = None
        self._warned_seg_err: bool = False
        self.state_key: int = next(_STATE_KEYS)

    def reset(self) -> None:
        self._seg_prob_ema = None
        self.state_key = next(_STATE_KEYS)

    def build(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        is_crowded: bool = False,
        stereo_bg_mask: Optional[np.ndarray] = None,
        segmentation_mode: str = "accurate",
    ) -> np.ndarray:
        """Dispatches between geometric, ultra-light retro pixelated Fast, and full-detail Accurate cutout."""
        seg_m = str(segmentation_mode).strip().lower()
        if seg_m == "geometric":
            return build_body_mask_fn(norm_lm, mw, mh)
        if seg_m == "fast":
            return self.build_fast(
                seg_mask_obj=seg_mask_obj,
                norm_lm=norm_lm,
                mw=mw,
                mh=mh,
                build_body_mask_fn=build_body_mask_fn,
                other_norm_lm=other_norm_lm,
                is_crowded=is_crowded,
            )
        return self.build_exact(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            stereo_bg_mask=stereo_bg_mask,
        )

    @staticmethod
    def unpack_other_lms(other_norm_lm: Any) -> List[Any]:
        """Normalizes either a single neighbor pose or a list of neighbor poses into a flat list."""
        if other_norm_lm is None:
            return []
        if isinstance(other_norm_lm, (list, tuple)) and len(other_norm_lm) > 0:
            first = other_norm_lm[0]
            if first is not None and not hasattr(first, "x"):
                return [lm for lm in other_norm_lm if lm is not None]
        return [other_norm_lm]

    def build_fast(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        is_crowded: bool = False,
    ) -> np.ndarray:
        """
        Ultra-lightweight real silhouette in retro PS Camera pixelated style:
          1. Downscales MediaPipe's neural segmentation probability map directly to 80x60.
          2. Applies fast temporal EMA at 80x60 (16x cheaper than 320x240) to stabilize edges.
          3. Thresholds directly (no GaussianBlur, morphologyEx, connectedComponents, or findContours).
          4. In 2P crowded overlap, splits cleanly along the midpoint between both dancers' torsos.
          5. Upscales 80x60 -> 320x240 with INTER_NEAREST for crisp 4x4 retro pixel blocks.
        """
        if seg_mask_obj is not None:
            try:
                seg_view = seg_mask_obj.numpy_view()
                if seg_view.ndim == 3:
                    seg_view = seg_view[:, :, 0]
                fw = min(int(self.FAST_MASK_W), mw)
                fh = min(int(self.FAST_MASK_H), mh)
                interp = cv2.INTER_AREA if (seg_view.shape[1] > fw or seg_view.shape[0] > fh) else cv2.INTER_LINEAR
                prob_low = cv2.resize(seg_view.astype(np.float32, copy=False), (fw, fh), interpolation=interp)

                if self._seg_prob_ema is None or self._seg_prob_ema.shape != prob_low.shape:
                    self._seg_prob_ema = prob_low.astype(np.float32, copy=True)
                else:
                    cv2.addWeighted(prob_low, 0.82, self._seg_prob_ema, 0.18, 0.0, dst=self._seg_prob_ema)

                low_bin = np.where(self._seg_prob_ema >= 0.38, np.uint8(255), np.uint8(0))

                # Lightweight multi-player anti-swallow split at 80x60 when dancers overlap
                other_list = self.unpack_other_lms(other_norm_lm)
                if is_crowded and other_list and norm_lm is not None:
                    my_cx = 0.5 * (float(norm_lm[LEFT_SHOULDER].x) + float(norm_lm[RIGHT_SHOULDER].x))
                    for ot_lm in other_list:
                        ot_cx = 0.5 * (float(ot_lm[LEFT_SHOULDER].x) + float(ot_lm[RIGHT_SHOULDER].x))
                        split_x = int(round(0.5 * (my_cx + ot_cx) * fw))
                        if my_cx < ot_cx and 0 <= split_x < fw:
                            low_bin[:, split_x:] = 0
                        elif my_cx > ot_cx and 0 < split_x <= fw:
                            low_bin[:, :split_x] = 0

                if int(np.count_nonzero(low_bin)) >= 12:
                    return cv2.resize(low_bin, (mw, mh), interpolation=cv2.INTER_NEAREST)
            except Exception as exc:
                if not self._warned_seg_err:
                    print(f"[WARN] Fast pixelated neural mask fallback to anatomical mask: {exc}")
                    self._warned_seg_err = True

        return build_body_mask_fn(norm_lm, mw, mh)

    def build_exact(
        self,
        seg_mask_obj: Any,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        other_norm_lm: Any = None,
        is_crowded: bool = False,
        stereo_bg_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Produces a tight, true-to-life 320x240 player silhouette directly from MediaPipe's
        neural segmentation tensor:
          1. Squeezes (H, W, 1) -> (H, W) float32 and resizes linearly to 320x240.
          2. Applies fast light temporal EMA (0.80 new / 0.20 prev) to suppress single-frame grain
             without creating motion ghost trails behind fast-moving arms.
          3. Applies a light 3x3 Gaussian blur on the probability map and thresholds at 0.36
             to keep hair, clothes, and limbs crisp without bloated edges.
          4. Keeps only connected components anchored to this dancer's visible landmarks so stray
             background objects are removed without clipping hair, clothes, or outstretched hands.
          5. In 2-player crowded mode (`is_crowded` and `other_norm_lm` present), isolates merged
             neural segmentation blobs so one player's silhouette never swallows the other dancer.
          6. Only falls back to `build_body_mask_fn` when neural segmentation is unavailable/empty.
        """
        neural_mask = None
        if seg_mask_obj is not None:
            try:
                seg_view = seg_mask_obj.numpy_view()
                if seg_view.ndim == 3:
                    seg_view = seg_view[:, :, 0]
                if seg_view.shape[0] != mh or seg_view.shape[1] != mw:
                    prob_small = cv2.resize(seg_view, (mw, mh), interpolation=cv2.INTER_LINEAR)
                else:
                    prob_small = seg_view.astype(np.float32, copy=False)

                if self._seg_prob_ema is None or self._seg_prob_ema.shape != prob_small.shape:
                    self._seg_prob_ema = prob_small.astype(np.float32, copy=True)
                else:
                    cv2.addWeighted(prob_small, 0.80, self._seg_prob_ema, 0.20, 0.0, dst=self._seg_prob_ema)

                smooth_prob = cv2.GaussianBlur(self._seg_prob_ema, (3, 3), 0)
                raw_bin = (smooth_prob >= 0.36).astype(np.uint8) * 255

                raw_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, self._ELLIPSE_3X3)
                raw_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_CLOSE, self._ELLIPSE_3X3)

                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin, connectivity=8)
                if num_labels > 1:
                    # Components touching a 9x9 patch around any visible landmark, gathered in one
                    # vectorised lookup (was one np.unique per landmark) and painted through a LUT.
                    anchor = np.zeros(num_labels, dtype=bool)
                    if norm_lm is not None:
                        ctr = []
                        for lm in norm_lm:
                            vis = float(getattr(lm, "visibility", 1.0))
                            pres = float(getattr(lm, "presence", 1.0))
                            if min(vis, pres) < 0.25:
                                continue
                            lx = int(round(float(lm.x) * (mw - 1)))
                            ly = int(round(float(lm.y) * (mh - 1)))
                            if 0 <= lx < mw and 0 <= ly < mh:
                                ctr.append((ly, lx))
                        if ctr:
                            c = np.asarray(ctr, dtype=np.int32)
                            ys = np.clip(c[:, 0:1] + self._PATCH_OFFS[None, :, 0], 0, mh - 1)
                            xs = np.clip(c[:, 1:2] + self._PATCH_OFFS[None, :, 1], 0, mw - 1)
                            anchor[labels[ys, xs].ravel()] = True
                            anchor[0] = False
                            anchor &= stats[:, cv2.CC_STAT_AREA] >= 12

                    if anchor.any():
                        lut = np.where(anchor, np.uint8(255), np.uint8(0))
                        neural_mask = lut[labels]
                    else:
                        areas = stats[1:, cv2.CC_STAT_AREA]
                        best_lbl = int(np.argmax(areas)) + 1
                        if int(areas[best_lbl - 1]) >= 60:
                            neural_mask = np.where(labels == best_lbl, np.uint8(255), np.uint8(0))

                my_anat_cache = None
                if neural_mask is not None and norm_lm is not None:
                    row_any = np.flatnonzero(neural_mask.any(axis=1))
                    if row_any.size > 0 and int(np.count_nonzero(neural_mask)) >= 60:
                        ny_min = int(row_any[0])
                        ny_max = int(row_any[-1])
                        ext_ys = []
                        for j_idx in (
                            NOSE, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
                            LEFT_INDEX, RIGHT_INDEX, LEFT_KNEE, RIGHT_KNEE,
                            LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,
                        ):
                            if j_idx < len(norm_lm):
                                lm = norm_lm[j_idx]
                                if float(getattr(lm, "visibility", 1.0)) >= 0.30:
                                    ly_f = float(lm.y)
                                    if 0.0 <= ly_f <= 1.0:
                                        ext_ys.append(int(round(ly_f * (mh - 1))))
                        if ext_ys:
                            nose_lm = norm_lm[NOSE] if len(norm_lm) > NOSE else None
                            lm_top = min(ext_ys)
                            if nose_lm is not None and float(getattr(nose_lm, "visibility", 1.0)) >= 0.30:
                                sh_l_lm = norm_lm[LEFT_SHOULDER]
                                sh_r_lm = norm_lm[RIGHT_SHOULDER]
                                sh_px = max(12.0, math.hypot(
                                    (float(sh_r_lm.x) - float(sh_l_lm.x)) * mw,
                                    (float(sh_r_lm.y) - float(sh_l_lm.y)) * mh,
                                ))
                                head_top = max(0, int(round(float(nose_lm.y) * (mh - 1) - sh_px * 0.42)))
                                lm_top = min(lm_top, head_top)
                            lm_bot = max(ext_ys)

                            need_top = (ny_min > 1 and lm_top < ny_min - 2)
                            need_bot = (ny_max < mh - 2 and lm_bot > ny_max + 2)
                            if need_top or need_bot:
                                my_anat_cache = build_body_mask_fn(norm_lm, mw, mh)
                                if my_anat_cache is not None:
                                    if need_top:
                                        cut_top = min(mh, ny_min + 3)
                                        neural_mask[:cut_top, :] = cv2.bitwise_or(
                                            neural_mask[:cut_top, :], my_anat_cache[:cut_top, :]
                                        )
                                    if need_bot:
                                        cut_bot = max(0, ny_max - 3)
                                        neural_mask[cut_bot:, :] = cv2.bitwise_or(
                                            neural_mask[cut_bot:, :], my_anat_cache[cut_bot:, :]
                                        )

                        # Surgical arm recovery: if motion blur (e.g., low-FPS webcam) causes neural
                        # segmentation to drop a visible arm while landmarks are still confident, restore
                        # only the missing arm segments so the player silhouette never loses an arm.
                        sh_l_a = norm_lm[LEFT_SHOULDER]
                        sh_r_a = norm_lm[RIGHT_SHOULDER]
                        sh_w_a = max(
                            14.0,
                            math.hypot(
                                (float(sh_r_a.x) - float(sh_l_a.x)) * mw,
                                (float(sh_r_a.y) - float(sh_l_a.y)) * mh,
                            ),
                        )
                        arm_thick = max(4, min(14, int(round(sh_w_a * 0.15))))
                        for s_i, e_i, w_i, h_i in (
                            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX),
                            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX),
                        ):
                            if max(s_i, e_i, w_i, h_i) >= len(norm_lm):
                                continue
                            lm_s, lm_e, lm_w, lm_h = norm_lm[s_i], norm_lm[e_i], norm_lm[w_i], norm_lm[h_i]
                            if min(float(getattr(lm_e, "visibility", 1.0)), float(getattr(lm_w, "visibility", 1.0))) < 0.35:
                                continue
                            ex = int(round(float(lm_e.x) * (mw - 1)))
                            ey = int(round(float(lm_e.y) * (mh - 1)))
                            wx = int(round(float(lm_w.x) * (mw - 1)))
                            wy = int(round(float(lm_w.y) * (mh - 1)))
                            if not (0 <= ex < mw and 0 <= ey < mh and 0 <= wx < mw and 0 <= wy < mh):
                                continue
                            mx, my = (ex + wx) // 2, (ey + wy) // 2
                            patch_w = neural_mask[max(0, wy - 2) : min(mh, wy + 3), max(0, wx - 2) : min(mw, wx + 3)]
                            patch_m = neural_mask[max(0, my - 2) : min(mh, my + 3), max(0, mx - 2) : min(mw, mx + 3)]
                            if int(np.count_nonzero(patch_w)) < 2 or int(np.count_nonzero(patch_m)) < 2:
                                sx = max(0, min(mw - 1, int(round(float(lm_s.x) * (mw - 1)))))
                                sy = max(0, min(mh - 1, int(round(float(lm_s.y) * (mh - 1)))))
                                cv2.line(neural_mask, (sx, sy), (ex, ey), 255, arm_thick + 2, lineType=cv2.LINE_AA)
                                cv2.line(neural_mask, (ex, ey), (wx, wy), 255, arm_thick, lineType=cv2.LINE_AA)
                                cv2.circle(neural_mask, (wx, wy), max(3, arm_thick // 2 + 1), 255, -1, lineType=cv2.LINE_AA)
                                if float(getattr(lm_h, "visibility", 1.0)) >= 0.30:
                                    hx_a = max(0, min(mw - 1, int(round(float(lm_h.x) * (mw - 1)))))
                                    hy_a = max(0, min(mh - 1, int(round(float(lm_h.y) * (mh - 1)))))
                                    cv2.line(neural_mask, (wx, wy), (hx_a, hy_a), 255, max(3, arm_thick - 1), lineType=cv2.LINE_AA)

                # PS4 Camera Depth-Gated Background Subtraction (Kinect-grade silhouette):
                # Carves out ONLY external background leaks (chairs/curtains/walls outside the dancer's
                # full anatomical torso+limbs envelope) so noisy SGBM patches on solid shirts/pants
                # can NEVER poke empty squares/holes inside the dancer's silhouette.
                if stereo_bg_mask is not None and neural_mask is not None and norm_lm is not None:
                    bg_m = stereo_bg_mask
                    if bg_m.shape[0] != mh or bg_m.shape[1] != mw:
                        bg_m = cv2.resize(bg_m, (mw, mh), interpolation=cv2.INTER_LINEAR)
                    if my_anat_cache is None:
                        my_anat_cache = build_body_mask_fn(norm_lm, mw, mh)
                    keep_body = (
                        cv2.dilate(my_anat_cache, self._ELLIPSE_15X15, iterations=1)
                        if my_anat_cache is not None
                        else np.zeros((mh, mw), dtype=np.uint8)
                    )
                    for lm in norm_lm:
                        vis = float(getattr(lm, "visibility", 1.0))
                        pres = float(getattr(lm, "presence", 1.0))
                        if min(vis, pres) < 0.30:
                            continue
                        lx = int(round(float(lm.x) * (mw - 1)))
                        ly = int(round(float(lm.y) * (mh - 1)))
                        if 0 <= lx < mw and 0 <= ly < mh:
                            cv2.circle(keep_body, (lx, ly), 12, 255, -1)
                    carve_bg = (bg_m >= 128) & (keep_body < 64)
                    if np.any(carve_bg):
                        candidate = neural_mask.copy()
                        candidate[carve_bg] = 0
                        # Fill any accidental enclosed internal pockets and keep core intact
                        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            filled = np.zeros_like(candidate)
                            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
                            # Only restore pixels that were originally inside neural_mask (preserves real arm/leg gaps)
                            candidate = cv2.bitwise_and(filled, neural_mask)
                        if int(np.count_nonzero(candidate)) >= max(60, int(np.count_nonzero(neural_mask) * 0.45)):
                            neural_mask = candidate

                # Multi-player Anti-Swallow Isolation: when dancers touch/overlap (is_crowded=True), MediaPipe's
                # neural segmentation can merge bodies into one connected component. Carve out pixels
                # belonging exclusively to any neighbor player's anatomical envelope outside ours.
                other_list = self.unpack_other_lms(other_norm_lm)
                if is_crowded and neural_mask is not None and other_list and norm_lm is not None:
                    my_anat = my_anat_cache if my_anat_cache is not None else build_body_mask_fn(norm_lm, mw, mh)
                    if my_anat is not None:
                        my_keep = cv2.dilate(my_anat, self._ELLIPSE_15X15, iterations=1)
                        for ot_lm in other_list:
                            other_anat = build_body_mask_fn(ot_lm, mw, mh)
                            if other_anat is not None:
                                stolen = (other_anat >= 64) & (my_keep < 64)
                                if np.any(stolen):
                                    neural_mask[stolen] = 0
            except Exception as exc:
                if not self._warned_seg_err:
                    print(f"[WARN] Neural segmentation mask fallback to anatomical mask: {exc}")
                    self._warned_seg_err = True
                neural_mask = None

        if neural_mask is not None and int(np.count_nonzero(neural_mask)) >= 60:
            return neural_mask

        return build_body_mask_fn(norm_lm, mw, mh)


__all__ = [
    "MORPH_KERNEL_SMALL",
    "MORPH_KERNEL_LARGE",
    "KINECT_V2_BODY_INDEX_ASPECT",
    "extract_joints_2d",
    "build_body_mask",
    "project_mask_to_kinect_v2_aspect",
    "SilhouetteMaskBuilder",
]
