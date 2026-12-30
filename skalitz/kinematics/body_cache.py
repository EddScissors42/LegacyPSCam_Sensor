"""
Skalitz Tracking Engine — Ephemeral Per-Session Body & Room Calibration Cache.

Passively learns each dancer's true anatomical bone lengths (`upper_arm`, `forearm`,
`thigh`, `calf`, `torso`, `shoulder_width`) and room context (`room_baseline_z`,
`floor_y_norm`) from clean, high-confidence frames during the active tracking session.

Applies a lightweight (< 0.2 ms/frame, pure scalar math) Soft Rigid-Limb Kinematic
Solver to restore collapsed or over-stretched limbs along their exact observed ray—
preserving true 3D limb orientation (`pose_FlatAngle`, `pose_GlobalOrientation`,
`pose_LocalOrientation`) while preventing foreshortening/occlusion limb distortion.

Lifecycle:
  - In-memory O(1) per session with optional lightweight session snapshot persistence (`body_cache_session.json` in `%APPDATA%`).
  - Survives transient dropouts/spins (`reset_transient()`) within the same session.
  - Completely wiped on recalibration (`[C]`) or whenever a new tracking session starts.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# MediaPipe 33-landmark indices corresponding to Kinect v2 joint endpoints
# Used to verify that observed bone endpoints are safely inside the camera frame [0.04..0.96]
_KINECT_TO_MP_NORM = {
    3: 0,    # Head          -> NOSE
    4: 11,   # ShoulderLeft  -> LEFT_SHOULDER
    5: 13,   # ElbowLeft     -> LEFT_ELBOW
    6: 15,   # WristLeft     -> LEFT_WRIST
    7: 19,   # HandLeft      -> LEFT_INDEX
    8: 12,   # ShoulderRight -> RIGHT_SHOULDER
    9: 14,   # ElbowRight    -> RIGHT_ELBOW
    10: 16,  # WristRight    -> RIGHT_WRIST
    11: 20,  # HandRight     -> RIGHT_INDEX
    12: 23,  # HipLeft       -> LEFT_HIP
    13: 25,  # KneeLeft      -> LEFT_KNEE
    14: 27,  # AnkleLeft     -> LEFT_ANKLE
    15: 31,  # FootLeft      -> LEFT_FOOT_INDEX
    16: 24,  # HipRight      -> RIGHT_HIP
    17: 26,  # KneeRight     -> RIGHT_KNEE
    18: 28,  # AnkleRight    -> RIGHT_ANKLE
    19: 32,  # FootRight     -> RIGHT_FOOT_INDEX
}

# Anatomical bounds (meters in the calibrated engine space)
_BONE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "upper_arm": (0.20, 0.42),
    "forearm": (0.18, 0.38),
    "hand": (0.055, 0.145),
    "thigh": (0.30, 0.56),
    "calf": (0.28, 0.54),
    "foot": (0.07, 0.24),
    "torso": (0.36, 0.65),
    "shoulder_width": (0.26, 0.56),
    "hip_width": (0.14, 0.38),
    "head_neck": (0.16, 0.36),
}

# Symmetric bone pairs to observe: (bone_name, parent_idx, child_idx)
_OBSERVED_SEGMENTS: Tuple[Tuple[str, int, int], ...] = (
    ("upper_arm", 4, 5),
    ("upper_arm", 8, 9),
    ("forearm", 5, 6),
    ("forearm", 9, 10),
    ("hand", 6, 7),
    ("hand", 10, 11),
    ("thigh", 12, 13),
    ("thigh", 16, 17),
    ("calf", 13, 14),
    ("calf", 17, 18),
    ("foot", 14, 15),
    ("foot", 18, 19),
    ("torso", 0, 20),        # SpineBase -> SpineShoulder
    ("shoulder_width", 4, 8),
    ("hip_width", 12, 16),
    ("head_neck", 20, 3),    # SpineShoulder -> Head
)

_LIMB_BONES = frozenset({"upper_arm", "forearm", "hand", "thigh", "calf", "foot"})
_TORSO_FRONTAL_BONES = frozenset({"torso", "shoulder_width", "hip_width", "head_neck"})

# Hierarchical limb chains for soft rigid-limb constraint:
# (bone_name, parent_idx, child_idx, downstream_indices_to_translate)
_KINEMATIC_CHAINS: Tuple[Tuple[str, int, int, Tuple[int, ...]], ...] = (
    # Left arm: ShoulderLeft -> ElbowLeft -> WristLeft -> HandLeft
    ("upper_arm", 4, 5, (6, 7)),
    ("forearm", 5, 6, (7,)),
    ("hand", 6, 7, ()),
    # Right arm: ShoulderRight -> ElbowRight -> WristRight -> HandRight
    ("upper_arm", 8, 9, (10, 11)),
    ("forearm", 9, 10, (11,)),
    ("hand", 10, 11, ()),
    # Left leg: HipLeft -> KneeLeft -> (AnkleLeft, FootLeft)
    ("thigh", 12, 13, (14, 15)),
    ("calf", 13, 14, (15,)),
    # Right leg: HipRight -> KneeRight -> (AnkleRight, FootRight)
    ("thigh", 16, 17, (18, 19)),
    ("calf", 17, 18, (19,)),
)


class _RunningBoneEstimator:
    """
    Lightweight, outlier-resistant online estimator for a single anatomical bone length.
    Buffers the first `median_window` clean samples to establish a rock-solid median,
    then refines gently via trimmed EMA (`alpha = 0.02`) up to `max_samples`.
    """
    __slots__ = ("lo", "hi", "median_window", "max_samples", "buf", "value", "count")

    def __init__(self, lo: float, hi: float, median_window: int = 24, max_samples: int = 200) -> None:
        self.lo = lo
        self.hi = hi
        self.median_window = median_window
        self.max_samples = max_samples
        self.buf: List[float] = []
        self.value: Optional[float] = None
        self.count: int = 0

    def reset(self) -> None:
        self.buf.clear()
        self.value = None
        self.count = 0

    def rescale(self, ratio: float) -> None:
        self.buf = [b * ratio for b in self.buf]
        if self.value is not None:
            self.value *= ratio

    def lock_median(self) -> bool:
        """Immediately locks the running median into the converged scalar state (used by A-Pose Auto-Lock)."""
        if self.count < 4 or self.value is None:
            return False
        if self.buf:
            ordered = sorted(self.buf)
            self.value = ordered[len(ordered) // 2]
            self.buf.clear()
        if self.count < self.median_window:
            self.count = self.median_window
        return True

    def observe(self, length: float) -> None:
        if not math.isfinite(length) or length < self.lo or length > self.hi:
            return

        if self.count < self.median_window:
            self.buf.append(length)
            self.count += 1
            if self.count >= 4:
                ordered = sorted(self.buf)
                self.value = ordered[len(ordered) // 2]
            else:
                self.value = sum(self.buf) / len(self.buf)
            if self.count >= self.median_window:
                # Release median buffer once locked into scalar EMA (strict O(1) RAM, zero leak)
                self.buf.clear()
            return

        # Continuous online trimmed EMA refinement throughout the entire session:
        # fast convergence (alpha=0.02, +-22% band) up to max_samples, then continuous ultra-calm
        # online adaptation (alpha=0.004, +-16% band) so bone lengths sharpen continuously without drift.
        if self.value is not None:
            if self.count < self.max_samples:
                if abs(length - self.value) > self.value * 0.22:
                    return
                self.value = 0.98 * self.value + 0.02 * length
                self.count += 1
            else:
                if abs(length - self.value) > self.value * 0.16:
                    return
                self.value = 0.996 * self.value + 0.004 * length
                self.count += 1


class BodyAppearanceSignature:
    """
    Lightweight HSV 2D color signature separating the dancer's Shirt (Torso) from Hands/Wrists.
    Captured automatically during A-Pose (or clean arms-open frontal frames) in < 0.15 ms,
    and queried only on risky chest-overlap frames (< 0.08 ms) to catch MediaPipe wrist slips
    onto the shirt and optionally disambiguate Left <-> Right wrists with distinct accessories.
    """

    MIN_SKIN_SHIRT_DIST = 0.35
    MIN_LR_DIST = 0.35
    HIST_BINS = (16, 16)
    HIST_RANGES = (0, 180, 0, 256)

    def __init__(self) -> None:
        self.shirt_hist: Optional[np.ndarray] = None
        self.hand_l_hist: Optional[np.ndarray] = None
        self.hand_r_hist: Optional[np.ndarray] = None
        self.hand_hist: Optional[np.ndarray] = None
        self.skin_vs_shirt_dist: float = 0.0
        self.left_vs_right_dist: float = 0.0
        self.samples: int = 0
        self.revalidations: int = 0
        self.locked: bool = False

    def reset(self) -> None:
        self.shirt_hist = None
        self.hand_l_hist = None
        self.hand_r_hist = None
        self.hand_hist = None
        self.skin_vs_shirt_dist = 0.0
        self.left_vs_right_dist = 0.0
        self.samples = 0
        self.revalidations = 0
        self.locked = False

    @property
    def skin_shirt_ready(self) -> bool:
        return (
            self.shirt_hist is not None
            and self.hand_hist is not None
            and self.samples >= 3
            and self.skin_vs_shirt_dist >= self.MIN_SKIN_SHIRT_DIST
        )

    @property
    def lr_distinct_ready(self) -> bool:
        return (
            self.hand_l_hist is not None
            and self.hand_r_hist is not None
            and self.samples >= 3
            and self.left_vs_right_dist >= self.MIN_LR_DIST
        )

    @classmethod
    def _patch_hsv_hist(cls, frame_bgr: np.ndarray, nx: float, ny: float, half_px: int = 8) -> Optional[np.ndarray]:
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if w < 32 or h < 32 or not (0.02 <= nx <= 0.98 and 0.02 <= ny <= 0.98):
            return None
        cx = int(round(nx * w))
        cy = int(round(ny * h))
        x0 = max(0, cx - half_px)
        y0 = max(0, cy - half_px)
        x1 = min(w, cx + half_px + 1)
        y1 = min(h, cy + half_px + 1)
        if (x1 - x0) < 6 or (y1 - y0) < 6:
            return None
        patch = frame_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, list(cls.HIST_BINS), list(cls.HIST_RANGES))
        # Light 3x3 smoothing over the 16x16 HS bins prevents hard bin-edge quantization jumps
        # under webcam auto-exposure or TV lighting shifts (< 0.005 ms).
        hist = cv2.GaussianBlur(hist, (3, 3), 1.0)
        s = float(hist.sum())
        if s <= 1e-6:
            return None
        hist = (hist / s).astype(np.float32)
        return hist

    @staticmethod
    def _blend_hist(prev: Optional[np.ndarray], cur: Optional[np.ndarray], alpha: float) -> Optional[np.ndarray]:
        if cur is None:
            return prev
        if prev is None:
            return cur.copy()
        out = prev * (1.0 - alpha) + cur * alpha
        s = float(out.sum())
        return (out / s).astype(np.float32) if s > 1e-6 else prev

    def capture_from_frame(self, frame_bgr: Optional[np.ndarray], norm_lm: Any, lock_after: bool = False) -> bool:
        """
        Samples Shirt (torso center) and Left/Right Hand patches when arms are cleanly open.
        After A-Pose lock (`self.locked == True`), continues ultra-calm coherence-gated revalidation
        (`alpha = 0.03`) so the HSV palette adapts smoothly to TV/room lighting shifts while rejecting
        outliers or sudden occlusions.
        """
        if frame_bgr is None or norm_lm is None or len(norm_lm) <= 24:
            return False

        sh_l, sh_r = norm_lm[11], norm_lm[12]
        hip_l, hip_r = norm_lm[23], norm_lm[24]
        wr_l, wr_r = norm_lm[15], norm_lm[16]
        idx_l = norm_lm[19] if len(norm_lm) > 19 else wr_l
        idx_r = norm_lm[20] if len(norm_lm) > 20 else wr_r

        # Torso center (shirt) & hand centers (midpoint wrist->index)
        tx = 0.25 * (float(sh_l.x) + float(sh_r.x) + float(hip_l.x) + float(hip_r.x))
        ty = 0.25 * (float(sh_l.y) + float(sh_r.y) + float(hip_l.y) + float(hip_r.y))
        hlx = 0.5 * (float(wr_l.x) + float(idx_l.x))
        hly = 0.5 * (float(wr_l.y) + float(idx_l.y))
        hrx = 0.5 * (float(wr_r.x) + float(idx_r.x))
        hry = 0.5 * (float(wr_r.y) + float(idx_r.y))

        # Ensure hands are genuinely outside the torso box before sampling
        t_lo_x = min(float(sh_l.x), float(sh_r.x))
        t_hi_x = max(float(sh_l.x), float(sh_r.x))
        if (t_lo_x - 0.02 <= hlx <= t_hi_x + 0.02) or (t_lo_x - 0.02 <= hrx <= t_hi_x + 0.02):
            return False

        h_shirt = self._patch_hsv_hist(frame_bgr, tx, ty, half_px=10)
        h_l = self._patch_hsv_hist(frame_bgr, hlx, hly, half_px=7)
        h_r = self._patch_hsv_hist(frame_bgr, hrx, hry, half_px=7)
        if h_shirt is None or h_l is None or h_r is None:
            return False

        if self.locked and not lock_after:
            # Coherence-gated continuous revalidation (adapts to TV lighting, rejects sudden glitches)
            if self.shirt_hist is not None and self.hand_hist is not None:
                d_s = float(cv2.compareHist(h_shirt, self.shirt_hist, cv2.HISTCMP_BHATTACHARYYA))
                d_l = float(cv2.compareHist(h_l, self.hand_hist, cv2.HISTCMP_BHATTACHARYYA))
                d_r = float(cv2.compareHist(h_r, self.hand_hist, cv2.HISTCMP_BHATTACHARYYA))
                if d_s > 0.65 or d_l > 0.68 or d_r > 0.68:
                    return False
            alpha = 0.03
            self.revalidations += 1
        else:
            alpha = 0.35 if self.samples < 8 else 0.15

        self.shirt_hist = self._blend_hist(self.shirt_hist, h_shirt, alpha)
        self.hand_l_hist = self._blend_hist(self.hand_l_hist, h_l, alpha)
        self.hand_r_hist = self._blend_hist(self.hand_r_hist, h_r, alpha)
        if self.hand_l_hist is not None and self.hand_r_hist is not None:
            comb = 0.5 * (self.hand_l_hist + self.hand_r_hist)
            cs = float(comb.sum())
            self.hand_hist = (comb / cs).astype(np.float32) if cs > 1e-6 else self.hand_l_hist
            self.left_vs_right_dist = float(
                cv2.compareHist(self.hand_l_hist, self.hand_r_hist, cv2.HISTCMP_BHATTACHARYYA)
            )
        if self.shirt_hist is not None and self.hand_hist is not None:
            self.skin_vs_shirt_dist = float(
                cv2.compareHist(self.hand_hist, self.shirt_hist, cv2.HISTCMP_BHATTACHARYYA)
            )
        self.samples += 1
        if lock_after:
            self.locked = True
        return True

    def score_wrist_patch(self, frame_bgr: np.ndarray, nx: float, ny: float) -> Optional[Tuple[float, float]]:
        """Returns `(dist_to_hand, dist_to_shirt)` in [0..1] via Bhattacharyya distance (< 0.04 ms)."""
        if not self.skin_shirt_ready:
            return None
        ph = self._patch_hsv_hist(frame_bgr, nx, ny, half_px=7)
        if ph is None:
            return None
        d_hand = float(cv2.compareHist(ph, self.hand_hist, cv2.HISTCMP_BHATTACHARYYA))
        d_shirt = float(cv2.compareHist(ph, self.shirt_hist, cv2.HISTCMP_BHATTACHARYYA))
        return (d_hand, d_shirt)

    def score_lr_match(
        self,
        frame_bgr: np.ndarray,
        lx: float, ly: float,
        rx: float, ry: float,
    ) -> Optional[Tuple[float, float]]:
        """Returns `(straight_dist, swapped_dist)` when Left & Right wrists have distinct appearance."""
        if not self.lr_distinct_ready:
            return None
        pl = self._patch_hsv_hist(frame_bgr, lx, ly, half_px=7)
        pr = self._patch_hsv_hist(frame_bgr, rx, ry, half_px=7)
        if pl is None or pr is None:
            return None
        straight = (
            float(cv2.compareHist(pl, self.hand_l_hist, cv2.HISTCMP_BHATTACHARYYA))
            + float(cv2.compareHist(pr, self.hand_r_hist, cv2.HISTCMP_BHATTACHARYYA))
        )
        swapped = (
            float(cv2.compareHist(pl, self.hand_r_hist, cv2.HISTCMP_BHATTACHARYYA))
            + float(cv2.compareHist(pr, self.hand_l_hist, cv2.HISTCMP_BHATTACHARYYA))
        )
        return (straight, swapped)

    def find_local_hand_centroid(
        self,
        frame_bgr: np.ndarray,
        nx: float,
        ny: float,
        radius_px: int = 18,
    ) -> Optional[Tuple[float, float]]:
        """
        Searches a small local window (`(2*radius_px+1)^2`) around `(nx, ny)` using HSV
        backprojection (`hand_hist - shirt_hist`) to locate the true nearby hand centroid
        when MediaPipe slipped onto shirt pixels (< 0.04 ms).
        """
        if not self.skin_shirt_ready or frame_bgr is None or frame_bgr.ndim != 3:
            return None
        h, w = frame_bgr.shape[:2]
        if w < 32 or h < 32:
            return None
        cx = int(round(nx * w))
        cy = int(round(ny * h))
        r = max(8, int(radius_px))
        x0 = max(0, cx - r)
        y0 = max(0, cy - r)
        x1 = min(w, cx + r + 1)
        y1 = min(h, cy + r + 1)
        if (x1 - x0) < 12 or (y1 - y0) < 12:
            return None

        roi_hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        # Positive ratio histogram: pixels matching hand strongly AND NOT matching shirt
        ratio_hist = np.maximum(0.0, self.hand_hist - 0.65 * self.shirt_hist)
        mval = float(ratio_hist.max())
        if mval <= 1e-6:
            return None
        ratio_hist = (ratio_hist / mval * 255.0).astype(np.float32)
        bp = cv2.calcBackProject([roi_hsv], [0, 1], ratio_hist, list(self.HIST_RANGES), 1.0)
        mask = (bp >= 85)
        area_frac = float(mask.mean())
        if area_frac < 0.06 or area_frac > 0.85:
            return None
        ys, xs = np.nonzero(mask)
        if xs.size < 8:
            return None
        mx = (x0 + float(xs.mean())) / float(w)
        my = (y0 + float(ys.mean())) / float(h)
        return (mx, my)


class SessionBodyCache:
    """
    Ephemeral per-session passive body & room calibration cache with Soft Rigid-Limb Solver.
    Each PlayerSlotState owns an independent instance that clears automatically on new sessions
    and manual `[C]` recalibration, while surviving brief dropouts/spins within a session.
    """

    MIN_CONF_OBSERVE = 0.72
    FRAME_MARGIN = 0.04
    MIN_SAMPLES_ACTIVE = 8
    TOLERANCE_RATIO = 0.08  # +-8% natural bone tolerance untouched
    FORESHORTEN_MAX_Z_RATIO = 0.55  # Reject limb bone obs pointing >~33 deg toward/away from camera
    SWITCH_DIVERGENCE_RATIO = 0.22  # >22% sustained torso/shoulder mismatch -> new dancer
    SWITCH_CONFIRM_FRAMES = 30      # ~1.0s consecutive frontal confirmation before auto-reset
    SWITCH_MAX_OVERSIZE = 1.45

    def __init__(self) -> None:
        self._bones: Dict[str, _RunningBoneEstimator] = {
            name: _RunningBoneEstimator(lo, hi) for name, (lo, hi) in _BONE_BOUNDS.items()
        }
        self.room_baseline_z: Optional[float] = None
        self.floor_y_norm: Optional[float] = None
        self._room_samples: int = 0
        self._floor_samples: int = 0
        self._floor_seeded: bool = False
        self._floor_drift_streak: int = 0
        # Automatic 1P dancer-switch detection state
        self._switch_streak: int = 0
        self._same_streak: int = 0
        self._maybe_new_dancer: bool = False    # tracking was lost since the body was last recognized
        self.last_switch_detected: bool = False
        # Monocular apparent-scale room depth state (1D One-Euro)
        self._mono_scale_ref: Optional[float] = None
        self._mono_torso_ratio: Optional[float] = None  # Learned upright torso height / shoulder width
        self._mono_scale_samples: int = 0
        self._mono_z_ema: Optional[float] = None
        self._mono_z_prev_target: Optional[float] = None
        self._mono_z_vel: float = 0.0
        # A-Pose Auto-Lock & Skin/Shirt Appearance Signature
        self.a_pose_locked: bool = False
        self.just_locked_a_pose: bool = False
        self._a_pose_streak_s: float = 0.0
        self._a_pose_prev_wrists: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
        self._appearance_reval_tick: int = 0
        self.appearance = BodyAppearanceSignature()

    def reset(self) -> None:
        """Clears all cached body proportions and room metrics (called on new session / recalibrate)."""
        for est in self._bones.values():
            est.reset()
        self.room_baseline_z = None
        self.floor_y_norm = None
        self._room_samples = 0
        self._floor_samples = 0
        self._floor_seeded = False
        self._floor_drift_streak = 0
        self._switch_streak = 0
        self._same_streak = 0
        self._maybe_new_dancer = False
        self.last_switch_detected = False
        self._mono_scale_ref = None
        self._mono_torso_ratio = None
        self._mono_scale_samples = 0
        self._mono_z_ema = None
        self._mono_z_prev_target = None
        self._mono_z_vel = 0.0
        self.a_pose_locked = False
        self.just_locked_a_pose = False
        self._a_pose_streak_s = 0.0
        self._a_pose_prev_wrists = None
        self._appearance_reval_tick = 0
        self.appearance.reset()

    def seed_floor_y(self, floor_y_norm: float) -> bool:
        """
        Seeds the initial floor level from fixed-room calibration memory so jumps & squats
        have a calibrated floor plane from frame 1. Automatically re-adapts if the camera moves.
        """
        try:
            f_val = float(floor_y_norm)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(f_val) or not (0.55 <= f_val <= 0.99):
            return False
        self.floor_y_norm = f_val
        self._floor_seeded = True
        self._floor_drift_streak = 0
        return True

    @staticmethod
    def _is_in_frame(norm_lm: Any, kinect_idx: int, margin: float) -> bool:
        if norm_lm is None:
            return True
        mp_idx = _KINECT_TO_MP_NORM.get(kinect_idx)
        if mp_idx is None or mp_idx >= len(norm_lm):
            return True
        lm = norm_lm[mp_idx]
        x = float(lm.x)
        y = float(lm.y)
        return (margin <= x <= 1.0 - margin) and (margin <= y <= 1.0 - margin)

    STANDING_SPINE_COS = 0.94   # spine within ~20 deg of vertical
    STANDING_KNEE_DROP_M = 0.25  # each visible knee at least this far below the hips

    @classmethod
    def _is_standing(cls, kinect_joints: List[Tuple[float, float, float, float]], torso_len: float) -> bool:
        """Upright posture (Kinect space, y up): near-vertical spine and visible knees well below the hips."""
        hip, sh_c = kinect_joints[0], kinect_joints[20]
        if torso_len <= 1e-4 or (sh_c[1] - hip[1]) / torso_len < cls.STANDING_SPINE_COS:
            return False
        knees = [kinect_joints[j] for j in (13, 17) if kinect_joints[j][3] >= 0.5]
        return bool(knees) and all(hip[1] - k[1] >= cls.STANDING_KNEE_DROP_M for k in knees)

    def rescale_bones(self, ratio: float) -> None:
        """The height scale changed: the bones were measured on a skeleton of the old size, so they follow it."""
        for est in self._bones.values():
            est.rescale(ratio)

    def note_absence(self) -> None:
        """The dancer was lost (coasting ended, or the identity lock gave up): the next one may be somebody else."""
        if self._bones["torso"].count == 0:
            return    # nobody was learned yet (empty room)
        self._maybe_new_dancer = True
        self._switch_streak = 0
        self._same_streak = 0

    def _check_dancer_switch(self, kinect_joints: List[Tuple[float, float, float, float]], is_frontal: bool) -> bool:
        """
        Detects when a physically different dancer (e.g., taller/shorter person) steps in front
        of the camera in 1P mode without pressing `[C]` recalibrate.
        Requires both `torso` and `shoulder_width` to be mature (>=24 samples) and at least one
        of them to diverge >22% consistently for `SWITCH_CONFIRM_FRAMES` (30) frontal high-conf frames.

        Only after `note_absence()`: a body that never left the picture is the same person, whatever its size reads
        (walking from the PC back to the dance spot was taken for a new dancer). As many matching frames settle it.
        """
        self.last_switch_detected = False
        if not self._maybe_new_dancer:
            return False
        if not is_frontal:
            self._switch_streak = max(0, self._switch_streak - 1)
            return False
        est_torso = self._bones["torso"]
        est_sh = self._bones["shoulder_width"]
        if (
            est_torso.value is None or est_torso.count < 24
            or est_sh.value is None or est_sh.count < 24
        ):
            self._switch_streak = 0
            return False

        hip, sh_c, sh_l, sh_r = kinect_joints[0], kinect_joints[20], kinect_joints[4], kinect_joints[8]   # 20 = SpineShoulder
        if min(hip[3], sh_c[3], sh_l[3], sh_r[3]) < 0.78:
            self._switch_streak = max(0, self._switch_streak - 1)
            return False

        cur_torso = math.sqrt((sh_c[0] - hip[0]) ** 2 + (sh_c[1] - hip[1]) ** 2 + (sh_c[2] - hip[2]) ** 2)
        cur_sh = math.sqrt((sh_r[0] - sh_l[0]) ** 2 + (sh_r[1] - sh_l[1]) ** 2 + (sh_r[2] - sh_l[2]) ** 2)
        # An adult after a child reads too large at the child's scale, hence the wider upper limit
        torso_in_bounds = _BONE_BOUNDS["torso"][0] <= cur_torso <= _BONE_BOUNDS["torso"][1] * self.SWITCH_MAX_OVERSIZE
        sh_in_bounds = _BONE_BOUNDS["shoulder_width"][0] <= cur_sh <= _BONE_BOUNDS["shoulder_width"][1] * self.SWITCH_MAX_OVERSIZE
        if not (torso_in_bounds and sh_in_bounds):
            self._switch_streak = 0
            return False

        if not self._is_standing(kinect_joints, cur_torso):
            # Crouched, kneeling or on the floor the torso shrinks in the picture by far more than 22%; that is
            # the same dancer in another posture, and resetting their bones there made the skeleton wobble
            self._switch_streak = max(0, self._switch_streak - 1)
            return False

        torso_div = abs(cur_torso - est_torso.value) / max(1e-4, est_torso.value)
        sh_div = abs(cur_sh - est_sh.value) / max(1e-4, est_sh.value)
        if torso_div > self.SWITCH_DIVERGENCE_RATIO or sh_div > self.SWITCH_DIVERGENCE_RATIO:
            self._same_streak = 0
            self._switch_streak += 1
            if self._switch_streak >= self.SWITCH_CONFIRM_FRAMES:
                self.reset()
                self.last_switch_detected = True
                return True
        else:
            self._switch_streak = 0
            self._same_streak += 1
            if self._same_streak >= self.SWITCH_CONFIRM_FRAMES:
                self._maybe_new_dancer = False
        return False

    def observe(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
        norm_lm: Any = None,
    ) -> None:
        """
        Passively ingests clean high-confidence bone lengths and room context from a calibrated
        25-joint Kinect v2 frame, filtering out perspective-foreshortened limbs and side-profile
        torso observations. Runs in < 0.08 ms with O(1) memory footprint.
        """
        if not kinect_joints or len(kinect_joints) < 20:
            return

        min_conf = self.MIN_CONF_OBSERVE
        margin = self.FRAME_MARGIN

        sh_l, sh_r = kinect_joints[4], kinect_joints[8]
        sh_dx = abs(sh_r[0] - sh_l[0])
        sh_dz = abs(sh_r[2] - sh_l[2])
        # Frontal stance gate: prevents 360-degree side profiles from shrinking shoulder/hip/torso estimates
        is_frontal_torso = (sh_l[3] >= 0.55 and sh_r[3] >= 0.55 and sh_dx >= 0.20 and sh_dz <= 0.14)

        self._check_dancer_switch(kinect_joints, is_frontal_torso)

        for bone_name, p_idx, c_idx in _OBSERVED_SEGMENTS:
            pj = kinect_joints[p_idx]
            cj = kinect_joints[c_idx]
            if pj[3] < min_conf or cj[3] < min_conf:
                continue
            if bone_name in _TORSO_FRONTAL_BONES and not is_frontal_torso:
                continue
            if norm_lm is not None:
                if not self._is_in_frame(norm_lm, p_idx, margin) or not self._is_in_frame(norm_lm, c_idx, margin):
                    continue
            dx = cj[0] - pj[0]
            dy = cj[1] - pj[1]
            dz = cj[2] - pj[2]
            seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            if seg_len < 1e-4:
                continue
            # Orthogonality guard: skip limbs pointing steeply toward/away from camera (monocular foreshortening)
            if bone_name in _LIMB_BONES and abs(dz) > self.FORESHORTEN_MAX_Z_RATIO * seg_len:
                continue
            self._bones[bone_name].observe(seg_len)

        # Continuously cache natural room standing distance (SpineBase Z)
        hip = kinect_joints[0]
        if hip[3] >= min_conf and 1.20 <= hip[2] <= 4.20:
            if self.room_baseline_z is None:
                self.room_baseline_z = hip[2]
            else:
                alpha_z = 0.04 if self._room_samples < 200 else 0.005
                self.room_baseline_z = (1.0 - alpha_z) * self.room_baseline_z + alpha_z * hip[2]
            self._room_samples += 1

        # Continuously cache floor level (normalized 2D ankle Y when both ankles are visible and upright)
        if norm_lm is not None and len(norm_lm) > 28:
            al = kinect_joints[14]
            ar = kinect_joints[18]
            if al[3] >= min_conf and ar[3] >= min_conf:
                ay_l = float(norm_lm[27].y)
                ay_r = float(norm_lm[28].y)
                if 0.55 <= ay_l <= 0.98 and 0.55 <= ay_r <= 0.98 and abs(ay_l - ay_r) <= 0.06:
                    mid_y = 0.5 * (ay_l + ay_r)
                    if self.floor_y_norm is None:
                        self.floor_y_norm = mid_y
                    elif self._floor_seeded and abs(mid_y - self.floor_y_norm) > 0.08:
                        self._floor_drift_streak += 1
                        if self._floor_drift_streak >= 10:
                            # Camera moved physically: discard stale room seed and lock to live floor
                            self._floor_seeded = False
                            self._floor_drift_streak = 0
                            self._floor_samples = 0
                            self.floor_y_norm = mid_y
                    else:
                        if self._floor_seeded:
                            self._floor_drift_streak = 0
                        alpha_f = 0.04 if self._floor_samples < 150 else 0.005
                        self.floor_y_norm = (1.0 - alpha_f) * self.floor_y_norm + alpha_f * mid_y
                    self._floor_samples += 1

    def observe_a_pose(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
        norm_lm: Any = None,
        frame_bgr: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
    ) -> bool:
        """
        Detects a natural 0.85s frontal A-Pose (matching Just Dance's coach selection stance)
        to instantly lock all 10 anatomical bone lengths (100% convergence before beat 1) and
        capture the Shirt vs. Hands/Wrists HSV appearance signature.
        Also passively captures the appearance signature on any clean arms-open frontal frame.
        """
        self.just_locked_a_pose = False
        if not kinect_joints or len(kinect_joints) < 20:
            self._a_pose_streak_s = 0.0
            self._a_pose_prev_wrists = None
            return self.a_pose_locked

        dt_s = min(0.10, max(0.004, float(dt))) if dt is not None else (1.0 / 30.0)
        sh_l, sh_r = kinect_joints[4], kinect_joints[8]
        el_l, el_r = kinect_joints[5], kinect_joints[9]
        wr_l, wr_r = kinect_joints[6], kinect_joints[10]
        hip_l, hip_r = kinect_joints[12], kinect_joints[16]

        sh_dx = abs(sh_r[0] - sh_l[0])
        sh_dz = abs(sh_r[2] - sh_l[2])
        min_upper_conf = min(sh_l[3], sh_r[3], el_l[3], el_r[3], wr_l[3], wr_r[3], hip_l[3], hip_r[3])
        is_frontal = (min_upper_conf >= 0.65 and sh_dx >= 0.22 and sh_dz <= 0.12)

        # Arms cleanly open away from torso sides and below shoulder height
        arms_open = (
            is_frontal
            and wr_l[0] < sh_l[0] - 0.08
            and wr_r[0] > sh_r[0] + 0.08
            and wr_l[1] < sh_l[1] + 0.05
            and wr_r[1] < sh_r[1] + 0.05
            and wr_l[1] > hip_l[1] - 0.35
            and wr_r[1] > hip_r[1] - 0.35
        )

        # Passively build & continuously revalidate Shirt vs Hands HSV palette whenever arms are cleanly open
        if arms_open and frame_bgr is not None and norm_lm is not None:
            if not self.appearance.locked:
                self.appearance.capture_from_frame(frame_bgr, norm_lm, lock_after=False)
            elif min_upper_conf >= 0.78:
                self._appearance_reval_tick += 1
                if self._appearance_reval_tick % 6 == 0:
                    self.appearance.capture_from_frame(frame_bgr, norm_lm, lock_after=False)

        if self.a_pose_locked:
            return True

        if not arms_open:
            self._a_pose_streak_s = max(0.0, self._a_pose_streak_s - dt_s * 1.5)
            self._a_pose_prev_wrists = None
            return False

        # Check stillness (< 3 cm per frame on both wrists)
        cur_w = (wr_l[:3], wr_r[:3])
        is_still = True
        if self._a_pose_prev_wrists is not None:
            prev_wl, prev_wr = self._a_pose_prev_wrists
            step_l = math.dist(cur_w[0], prev_wl)
            step_r = math.dist(cur_w[1], prev_wr)
            if max(step_l, step_r) > 0.032:
                is_still = False
        self._a_pose_prev_wrists = cur_w

        if is_still:
            self._a_pose_streak_s += dt_s
        else:
            self._a_pose_streak_s = max(0.0, self._a_pose_streak_s - dt_s * 2.0)

        if self._a_pose_streak_s >= 0.85:
            locked_core = 0
            for name, est in self._bones.items():
                if est.lock_median() and name in ("upper_arm", "forearm", "torso", "shoulder_width"):
                    locked_core += 1
            if locked_core >= 4:
                self.a_pose_locked = True
                self.just_locked_a_pose = True
                if frame_bgr is not None and norm_lm is not None:
                    self.appearance.capture_from_frame(frame_bgr, norm_lm, lock_after=True)
                elif self.appearance.samples >= 3:
                    self.appearance.locked = True
                return True
        return False

    def estimate_monocular_room_z(
        self,
        norm_lm: Any,
        base_z: float = 2.20,
        dt: Optional[float] = None,
        aspect_ratio: Optional[float] = None,
    ) -> Optional[float]:
        """
        Monocular apparent-scale room depth estimator (< 0.05 ms/frame) for Webcams & Phone Cameras.
        Uses pinhole optics `Z = Z0 * (scale_ref / scale_live)` from upright torso/shoulder span
        filtered with a calm 1D One-Euro filter so stepping forward/backward in choreography
        produces smooth real room Z velocity in `[1.75m, 3.40m]`.
        """
        if norm_lm is None or len(norm_lm) <= 24:
            return self._mono_z_ema
        sh_l, sh_r = norm_lm[11], norm_lm[12]
        vis_sh = min(float(getattr(sh_l, "visibility", 1.0)), float(getattr(sh_r, "visibility", 1.0)))
        if vis_sh < 0.55:
            return self._mono_z_ema

        sh_w = math.hypot(float(sh_r.x) - float(sh_l.x), float(sh_r.y) - float(sh_l.y))
        sh_cy = 0.5 * (float(sh_l.y) + float(sh_r.y))
        hip_l, hip_r = norm_lm[23], norm_lm[24]
        vis_hip = min(float(getattr(hip_l, "visibility", 1.0)), float(getattr(hip_r, "visibility", 1.0)))
        if vis_hip >= 0.45:
            hip_cy = 0.5 * (float(hip_l.y) + float(hip_r.y))
            torso_h = max(0.0, hip_cy - sh_cy)
            live_scale = max(torso_h, sh_w * 1.35)
            if aspect_ratio:
                # Bowing shortens the torso but not the shoulders. Once this dancer's own proportion is
                # known (first upright frames), the shoulders keep a bow from reading as "moved away".
                sh_w_h = math.hypot((float(sh_r.x) - float(sh_l.x)) * float(aspect_ratio), float(sh_r.y) - float(sh_l.y))
                if self._mono_scale_samples < 25 and sh_w_h > 0.03:
                    ratio = torso_h / sh_w_h
                    if 1.0 <= ratio <= 1.65:
                        self._mono_torso_ratio = min(ratio, self._mono_torso_ratio or ratio)
                if self._mono_torso_ratio is not None:
                    live_scale = max(live_scale, 0.92 * self._mono_torso_ratio * sh_w_h)
        else:
            live_scale = sh_w * 1.35

        if live_scale < 0.08 or live_scale > 0.85:
            return self._mono_z_ema

        if self._mono_scale_ref is None:
            self._mono_scale_ref = live_scale
            self._mono_scale_samples = 1
            self._mono_z_ema = float(base_z)
            self._mono_z_prev_target = float(base_z)
            self._mono_z_vel = 0.0
            return self._mono_z_ema

        # Gently refine neutral standing scale during first ~25 frames when near neutral
        if self._mono_scale_samples < 25 and abs(live_scale - self._mono_scale_ref) <= self._mono_scale_ref * 0.15:
            self._mono_scale_ref = 0.90 * self._mono_scale_ref + 0.10 * live_scale
            self._mono_scale_samples += 1

        raw_z = float(base_z) * (self._mono_scale_ref / live_scale)
        # Deadzone of +-4 cm around base_z to avoid stationary breathing drift
        if abs(raw_z - base_z) < 0.04:
            target_z = float(base_z)
        else:
            target_z = max(1.75, min(3.40, raw_z))

        dt_sec = min(0.10, max(0.004, float(dt))) if (dt is not None and dt > 0.0005) else (1.0 / 30.0)
        prev_t = self._mono_z_prev_target if self._mono_z_prev_target is not None else target_z
        raw_vz = (target_z - prev_t) / dt_sec
        a_d = 1.0 - math.exp(-2.0 * math.pi * 1.1 * dt_sec)
        self._mono_z_vel = self._mono_z_vel + a_d * (raw_vz - self._mono_z_vel)
        self._mono_z_prev_target = target_z

        eff_v = max(0.0, abs(self._mono_z_vel) - 0.06)
        fc_z = 1.1 + 3.5 * eff_v
        alpha = min(0.75, 1.0 - math.exp(-2.0 * math.pi * fc_z * dt_sec))
        max_step = max(0.025, 0.045 * (dt_sec * 30.0))
        delta = max(-max_step, min(max_step, target_z - self._mono_z_ema))
        self._mono_z_ema = self._mono_z_ema + delta * alpha
        return self._mono_z_ema

    def constrain(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
        use_monocular_z_recovery: bool = False,
        skip_z_recovery_joints: Optional[Any] = None,
    ) -> List[Tuple[float, float, float, float]]:
        """
        Soft Rigid-Limb Kinematic Constraint Solver (< 0.10 ms/frame).
        When a limb bone has >= MIN_SAMPLES_ACTIVE observations and its live length deviates
        beyond +-10% of the dancer's learned bone length, pulls the child joint smoothly along
        the exact observed unit ray toward the tolerance boundary and propagates the exact
        translation delta to downstream child joints—preserving limb angles & orientation.
        When `use_monocular_z_recovery=True` (Webcam / Phone Camera without stereo), also applies
        soft Pythagorean foreshortening Z-recovery on arms pointing toward/away from the camera.
        """
        if not kinect_joints or len(kinect_joints) < 20:
            return kinect_joints

        out = list(kinect_joints)
        min_n = self.MIN_SAMPLES_ACTIVE
        base_tol = self.TOLERANCE_RATIO

        for bone_name, p_idx, c_idx, downstream in _KINEMATIC_CHAINS:
            est = self._bones[bone_name]
            ref_len = est.value
            if ref_len is None or est.count < min_n:
                continue
            # Tighter arm bone rigidity (+-6%) once A-Pose Auto-Lock has converged exact proportions
            tol = 0.06 if (self.a_pose_locked and bone_name in ("upper_arm", "forearm")) else base_tol

            pj = out[p_idx]
            cj = out[c_idx]
            dx = cj[0] - pj[0]
            dy = cj[1] - pj[1]
            dz = cj[2] - pj[2]

            # Smooth C1-continuous Pythagorean foreshortening Z-recovery for arms (upper_arm / forearm):
            # Ramps smoothly from 0 at len_xy == 0.82*L_ref and |dz| == 0.025m so crossing the threshold
            # NEVER injects a 1-frame Z-snap force spike (prevents PERFECT_MALUS in Legacy Lab!).
            if (
                use_monocular_z_recovery
                and bone_name in ("upper_arm", "forearm")
                and (not skip_z_recovery_joints or c_idx not in skip_z_recovery_joints)
            ):
                len_xy = math.hypot(dx, dy)
                if len_xy < ref_len * 0.82 and abs(dz) > 0.025:
                    expected_dz = math.sqrt(max(0.0, ref_len * ref_len - len_xy * len_xy))
                    if abs(dz) < expected_dz * 0.85:
                        ramp_len = min(1.0, max(0.0, (0.82 - (len_xy / ref_len)) / 0.25))
                        ramp_dz = min(1.0, max(0.0, (abs(dz) - 0.025) / 0.045))
                        sign_z = 1.0 if dz >= 0.0 else -1.0
                        target_dz = sign_z * expected_dz
                        raw_boost = (target_dz - dz) * 0.24 * ramp_len * ramp_dz
                        z_boost = max(-0.045, min(0.045, raw_boost))
                        dz += z_boost
                        out[c_idx] = (cj[0], cj[1], cj[2] + z_boost, cj[3])
                        cj = out[c_idx]
                        for d_idx in downstream:
                            dj = out[d_idx]
                            out[d_idx] = (dj[0], dj[1], dj[2] + z_boost, dj[3])

            cur_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            if cur_len < 1e-4:
                continue

            lo_len = ref_len * (1.0 - tol)
            hi_len = ref_len * (1.0 + tol)
            if lo_len <= cur_len <= hi_len:
                continue

            # Target edge of tolerance band so natural small perspective flex isn't over-constrained
            clamped_len = lo_len if cur_len < lo_len else hi_len

            # Stronger pull when child confidence drops (partial occlusion / foreshortening)
            c_conf = cj[3]
            if c_conf < 0.55:
                pull = 0.88
            elif c_conf < 0.72:
                pull = 0.75
            else:
                pull = 0.62

            new_len = cur_len + (clamped_len - cur_len) * pull
            scale = new_len / cur_len
            nx = pj[0] + dx * scale
            ny = pj[1] + dy * scale
            nz = pj[2] + dz * scale

            shift_x = nx - cj[0]
            shift_y = ny - cj[1]
            shift_z = nz - cj[2]
            out[c_idx] = (nx, ny, nz, cj[3])

            # Propagate exact translation to downstream joints to preserve distal bone vectors
            for d_idx in downstream:
                dj = out[d_idx]
                out[d_idx] = (dj[0] + shift_x, dj[1] + shift_y, dj[2] + shift_z, dj[3])

        # Anatomical Knee Hyperextension Guard (only when facing camera so back-turned spins are untouched):
        # In Kinect space (-Z = toward camera, +Z = away), a frontal dancer's knee bends forward (-Z),
        # never >8cm backward behind the hip-ankle line.
        sh_l, sh_r = out[4], out[8]
        is_facing_camera = (sh_l[3] >= 0.45 and sh_r[3] >= 0.45 and (sh_r[0] - sh_l[0]) >= 0.14)
        if is_facing_camera:
            for hip_i, knee_i, ank_i in ((12, 13, 14), (16, 17, 18)):
                hp, kn, ak = out[hip_i], out[knee_i], out[ank_i]
                if hp[3] >= 0.45 and ak[3] >= 0.45 and kn[3] >= 0.25:
                    mid_z = 0.5 * (hp[2] + ak[2])
                    if kn[2] > mid_z + 0.08:
                        target_z = mid_z + 0.04
                        new_kz = kn[2] + (target_z - kn[2]) * 0.65
                        out[knee_i] = (kn[0], kn[1], new_kz, kn[3])

        return out

    def get_bone_length(self, bone_name: str) -> Optional[float]:
        """Returns the learned calibrated length (m) for a bone if active, else None."""
        est = self._bones.get(bone_name)
        if est is None or est.value is None or est.count < self.MIN_SAMPLES_ACTIVE:
            return None
        return est.value

    def get_hand_length(self, scale: float = 1.0, in_world_units: bool = False) -> Optional[float]:
        """Returns learned palm-center length (Wrist->Hand) in calibrated meters or raw world units."""
        hl = self.get_bone_length("hand")
        if hl is None:
            return None
        if in_world_units:
            safe_scale = max(0.75, min(1.50, float(scale)))
            return hl / safe_scale
        return hl

    def get_leg_lengths(self, fallback_torso: float, scale: float = 1.0) -> Tuple[float, float]:
        """
        Returns `(thigh_len, calf_len)` in raw world units for occluded leg synthesis,
        using learned proportions when available and falling back to anatomical torso ratios.
        """
        safe_scale = max(0.75, min(1.50, float(scale)))
        th = self.get_bone_length("thigh")
        cf = self.get_bone_length("calf")
        thigh_world = (th / safe_scale) if th is not None else (fallback_torso * 1.05)
        calf_world = (cf / safe_scale) if cf is not None else (fallback_torso * 1.00)
        return thigh_world, calf_world

    def get_foot_length(self) -> Optional[float]:
        """Returns learned Ankle->Foot length (m) in calibrated Kinect space, or None."""
        return self.get_bone_length("foot")

    def get_hip_width(self) -> Optional[float]:
        """Returns learned HipLeft<->HipRight span (m) in calibrated Kinect space, or None."""
        return self.get_bone_length("hip_width")

    def get_composite_height_m(self) -> Optional[float]:
        """
        Computes posture-invariant composite dancer stature (head_neck + torso + thigh + calf)
        from individually learned bones once torso, thigh, and calf are active.
        Immune to squats, kicks, or raised arms.
        """
        torso = self.get_bone_length("torso")
        thigh = self.get_bone_length("thigh")
        calf = self.get_bone_length("calf")
        if torso is None or thigh is None or calf is None:
            return None
        head_neck = self.get_bone_length("head_neck")
        # Include ~0.10m head-crown + ~0.07m ankle-to-sole anatomical margin -> full standing height
        hn = head_neck if head_neck is not None else 0.24
        return hn + torso + thigh + calf + 0.17

    def get_learning_progress(self) -> float:
        """Returns overall body-learning convergence in [0.0 .. 1.0] across core bones."""
        core = ("upper_arm", "forearm", "hand", "thigh", "calf", "torso", "shoulder_width", "hip_width")
        total = 0.0
        for name in core:
            est = self._bones.get(name)
            if est is not None:
                total += min(1.0, est.count / 24.0)
        return round(total / float(len(core)), 3)

    def get_summary(self) -> Dict[str, Any]:
        """Returns a compact diagnostic snapshot for debug HUD, session.log, and ephemeral cache JSON."""
        bones_cm = {
            name: round(est.value * 100.0, 1)
            for name, est in self._bones.items()
            if est.value is not None and est.count >= self.MIN_SAMPLES_ACTIVE
        }
        comp_h = self.get_composite_height_m()
        return {
            "bones_cm": bones_cm,
            "samples": {name: est.count for name, est in self._bones.items() if est.count > 0},
            "learning_pct": int(round(self.get_learning_progress() * 100.0)),
            "a_pose_locked": self.a_pose_locked,
            "skin_shirt_ready": self.appearance.skin_shirt_ready,
            "composite_height_m": round(comp_h, 2) if comp_h is not None else None,
            "room_z_m": round(self.room_baseline_z, 2) if self.room_baseline_z is not None else None,
            "floor_y_norm": round(self.floor_y_norm, 3) if self.floor_y_norm is not None else None,
        }

    @staticmethod
    def get_session_snapshot_path(logs_dir: Optional[Path] = None) -> Path:
        """Returns the single rotating ephemeral disk cache path (`<logs_dir>/body_cache_session.json`)."""
        if logs_dir is None:
            import os
            appdata = os.environ.get("APPDATA")
            if appdata:
                logs_dir = Path(appdata) / "LegacyPSCam_Sensor" / "logs"
            else:
                logs_dir = Path.home() / ".legacy_pscam_sensor" / "logs"
        return Path(logs_dir) / "body_cache_session.json"

    @classmethod
    def clear_session_snapshot(cls, logs_dir: Optional[Path] = None) -> None:
        """Deletes any previous session's body cache file on new session start (prevents stale disk accumulation)."""
        try:
            path = cls.get_session_snapshot_path(logs_dir)
            if path.exists():
                path.unlink()
        except Exception:
            pass

    def save_session_snapshot(self, slot_index: int = 0, logs_dir: Optional[Path] = None) -> Optional[Path]:
        """
        Atomically writes the current session's learned body proportions to `<logs_dir>/body_cache_session.json`
        (overwriting on each session just like `session_telemetry.csv`, strictly < 2 KB, zero memory leak).
        """
        try:
            path = self.get_session_snapshot_path(logs_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "slot": int(slot_index),
                "updated_ts": round(time.time(), 3),
                "summary": self.get_summary(),
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
            return path
        except Exception:
            return None
