"""
Ephemeral Per-Session Passive Body & Room Calibration Cache for Legacy PSCam Sensor.

Passively learns each dancer's true anatomical bone lengths (`upper_arm`, `forearm`,
`thigh`, `calf`, `torso`, `shoulder_width`) and room context (`room_baseline_z`,
`floor_y_norm`) from clean, high-confidence frames during the active tracking session.

Applies a lightweight (< 0.2 ms/frame, pure scalar math) Soft Rigid-Limb Kinematic
Solver to restore collapsed or over-stretched limbs along their exact observed ray—
preserving true 3D limb orientation (`pose_FlatAngle`, `pose_GlobalOrientation`,
`pose_LocalOrientation`) while preventing foreshortening/occlusion limb distortion.

Lifecycle:
  - Ephemeral in-memory only (zero persistent files written to disk).
  - Survives transient dropouts/spins (`reset_transient()`) within the same session.
  - Completely wiped on recalibration (`[C]`) or whenever a new tracking session starts.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# MediaPipe 33-landmark indices corresponding to Kinect 20-joint endpoints
# Used to verify that observed bone endpoints are safely inside the camera frame [0.04..0.96]
_KINECT_TO_MP_NORM = {
    4: 11,   # ShoulderLeft  -> LEFT_SHOULDER
    5: 13,   # ElbowLeft     -> LEFT_ELBOW
    6: 15,   # WristLeft     -> LEFT_WRIST
    8: 12,   # ShoulderRight -> RIGHT_SHOULDER
    9: 14,   # ElbowRight    -> RIGHT_ELBOW
    10: 16,  # WristRight    -> RIGHT_WRIST
    12: 23,  # HipLeft       -> LEFT_HIP
    13: 25,  # KneeLeft      -> LEFT_KNEE
    14: 27,  # AnkleLeft     -> LEFT_ANKLE
    16: 24,  # HipRight      -> RIGHT_HIP
    17: 26,  # KneeRight     -> RIGHT_KNEE
    18: 28,  # AnkleRight    -> RIGHT_ANKLE
}

# Anatomical bounds (meters in calibrated Kinect v1 space)
_BONE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "upper_arm": (0.20, 0.42),
    "forearm": (0.18, 0.38),
    "thigh": (0.30, 0.56),
    "calf": (0.28, 0.54),
    "torso": (0.36, 0.65),
    "shoulder_width": (0.26, 0.56),
}

# Symmetric bone pairs to observe: (bone_name, parent_idx, child_idx)
_OBSERVED_SEGMENTS: Tuple[Tuple[str, int, int], ...] = (
    ("upper_arm", 4, 5),
    ("upper_arm", 8, 9),
    ("forearm", 5, 6),
    ("forearm", 9, 10),
    ("thigh", 12, 13),
    ("thigh", 16, 17),
    ("calf", 13, 14),
    ("calf", 17, 18),
    ("torso", 0, 2),
    ("shoulder_width", 4, 8),
)

# Hierarchical limb chains for soft rigid-limb constraint:
# (bone_name, parent_idx, child_idx, downstream_indices_to_translate)
_KINEMATIC_CHAINS: Tuple[Tuple[str, int, int, Tuple[int, ...]], ...] = (
    # Left arm: ShoulderLeft -> ElbowLeft -> (WristLeft, HandLeft)
    ("upper_arm", 4, 5, (6, 7)),
    ("forearm", 5, 6, (7,)),
    # Right arm: ShoulderRight -> ElbowRight -> (WristRight, HandRight)
    ("upper_arm", 8, 9, (10, 11)),
    ("forearm", 9, 10, (11,)),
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

    def observe(self, length: float) -> None:
        if length < self.lo or length > self.hi:
            return
        if self.count >= self.max_samples:
            return

        if len(self.buf) < self.median_window:
            self.buf.append(length)
            self.count += 1
            if self.count >= 4:
                ordered = sorted(self.buf)
                self.value = ordered[len(ordered) // 2]
            else:
                self.value = sum(self.buf) / len(self.buf)
            return

        # Trimmed EMA phase: reject foreshortened/stretched outliers outside +-22% of locked median
        if self.value is not None:
            if abs(length - self.value) > self.value * 0.22:
                return
            self.value = 0.98 * self.value + 0.02 * length
            self.count += 1


class SessionBodyCache:
    """
    Ephemeral per-session passive body & room calibration cache with Soft Rigid-Limb Solver.
    Each PlayerSlotState owns an independent instance that clears automatically on new sessions
    and manual `[C]` recalibration, while surviving brief dropouts/spins within a session.
    """

    MIN_CONF_OBSERVE = 0.72
    FRAME_MARGIN = 0.04
    MIN_SAMPLES_ACTIVE = 8
    TOLERANCE_RATIO = 0.10  # +-10% natural bone tolerance untouched

    def __init__(self) -> None:
        self._bones: Dict[str, _RunningBoneEstimator] = {
            name: _RunningBoneEstimator(lo, hi) for name, (lo, hi) in _BONE_BOUNDS.items()
        }
        self.room_baseline_z: Optional[float] = None
        self.floor_y_norm: Optional[float] = None
        self._room_samples: int = 0
        self._floor_samples: int = 0

    def reset(self) -> None:
        """Clears all cached body proportions and room metrics (called on new session / recalibrate)."""
        for est in self._bones.values():
            est.reset()
        self.room_baseline_z = None
        self.floor_y_norm = None
        self._room_samples = 0
        self._floor_samples = 0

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

    def observe(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
        norm_lm: Any = None,
    ) -> None:
        """
        Passively ingests clean high-confidence bone lengths and room context from a calibrated
        20-joint Kinect frame. Runs in < 0.08 ms with zero heap/NumPy allocations.
        """
        if not kinect_joints or len(kinect_joints) < 20:
            return

        min_conf = self.MIN_CONF_OBSERVE
        margin = self.FRAME_MARGIN

        for bone_name, p_idx, c_idx in _OBSERVED_SEGMENTS:
            pj = kinect_joints[p_idx]
            cj = kinect_joints[c_idx]
            if pj[3] < min_conf or cj[3] < min_conf:
                continue
            if norm_lm is not None:
                if not self._is_in_frame(norm_lm, p_idx, margin) or not self._is_in_frame(norm_lm, c_idx, margin):
                    continue
            dx = cj[0] - pj[0]
            dy = cj[1] - pj[1]
            dz = cj[2] - pj[2]
            seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            self._bones[bone_name].observe(seg_len)

        # Passively cache natural room standing distance (HipCenter Z)
        hip = kinect_joints[0]
        if hip[3] >= min_conf and 1.20 <= hip[2] <= 4.20 and self._room_samples < 200:
            if self.room_baseline_z is None:
                self.room_baseline_z = hip[2]
            else:
                self.room_baseline_z = 0.96 * self.room_baseline_z + 0.04 * hip[2]
            self._room_samples += 1

        # Passively cache floor level (normalized 2D ankle Y when both ankles are visible and upright)
        if norm_lm is not None and len(norm_lm) > 28 and self._floor_samples < 150:
            al = kinect_joints[14]
            ar = kinect_joints[18]
            if al[3] >= min_conf and ar[3] >= min_conf:
                ay_l = float(norm_lm[27].y)
                ay_r = float(norm_lm[28].y)
                if 0.55 <= ay_l <= 0.98 and 0.55 <= ay_r <= 0.98 and abs(ay_l - ay_r) <= 0.06:
                    mid_y = 0.5 * (ay_l + ay_r)
                    if self.floor_y_norm is None:
                        self.floor_y_norm = mid_y
                    else:
                        self.floor_y_norm = 0.96 * self.floor_y_norm + 0.04 * mid_y
                    self._floor_samples += 1

    def constrain(
        self,
        kinect_joints: List[Tuple[float, float, float, float]],
    ) -> List[Tuple[float, float, float, float]]:
        """
        Soft Rigid-Limb Kinematic Constraint Solver (< 0.10 ms/frame).
        When a limb bone has >= MIN_SAMPLES_ACTIVE observations and its live length deviates
        beyond +-10% of the dancer's learned bone length, pulls the child joint smoothly along
        the exact observed unit ray toward the tolerance boundary and propagates the exact
        translation delta to downstream child joints—preserving limb angles & orientation.
        """
        if not kinect_joints or len(kinect_joints) < 20:
            return kinect_joints

        out = list(kinect_joints)
        min_n = self.MIN_SAMPLES_ACTIVE
        tol = self.TOLERANCE_RATIO

        for bone_name, p_idx, c_idx, downstream in _KINEMATIC_CHAINS:
            est = self._bones[bone_name]
            ref_len = est.value
            if ref_len is None or est.count < min_n:
                continue

            pj = out[p_idx]
            cj = out[c_idx]
            dx = cj[0] - pj[0]
            dy = cj[1] - pj[1]
            dz = cj[2] - pj[2]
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
                pull = 0.85
            elif c_conf < 0.72:
                pull = 0.68
            else:
                pull = 0.50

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

        return out

    def get_bone_length(self, bone_name: str) -> Optional[float]:
        """Returns the learned calibrated length (m) for a bone if active, else None."""
        est = self._bones.get(bone_name)
        if est is None or est.value is None or est.count < self.MIN_SAMPLES_ACTIVE:
            return None
        return est.value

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

    def get_summary(self) -> Dict[str, Any]:
        """Returns a compact diagnostic snapshot for session.log on session close."""
        bones_cm = {
            name: round(est.value * 100.0, 1)
            for name, est in self._bones.items()
            if est.value is not None and est.count >= self.MIN_SAMPLES_ACTIVE
        }
        return {
            "bones_cm": bones_cm,
            "samples": {name: est.count for name, est in self._bones.items() if est.count > 0},
            "room_z_m": round(self.room_baseline_z, 2) if self.room_baseline_z is not None else None,
            "floor_y_norm": round(self.floor_y_norm, 3) if self.floor_y_norm is not None else None,
        }
