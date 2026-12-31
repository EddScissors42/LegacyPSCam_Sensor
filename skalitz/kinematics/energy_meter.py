"""
8-Articulation EnergyFactor Meter for the Skalitz Tracking Engine.

Mirrors the eight articulations that Legacy Lab (`motion_EnergyFactor_*`) reads for camera
scoring and Just Sweat intensity:
  - Arms (4): ShoulderLeft (SL), ElbowLeft (EL), ShoulderRight (SR), ElbowRight (ER)
  - Legs (4): HipLeft (HL), KneeLeft (KL), HipRight (HR), KneeRight (KR)

Ball joints (shoulders, hips) are measured as 3D angular speed of the limb bone expressed
in the torso's orthonormal frame, so rigid whole-body translation or yaw never leaks into
limb energy. Hinge joints (elbows, knees) are measured as flexion/extension angular speed.

Pure Python/NumPy (< 0.05 ms/frame), 100% isolated inside `skalitz/`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence, Tuple

import numpy as np

from skalitz.kinematics.landmarks import (
    ANKLE_LEFT,
    ANKLE_RIGHT,
    ELBOW_LEFT,
    ELBOW_RIGHT,
    HIP_LEFT,
    HIP_RIGHT,
    JOINT_COUNT,
    KNEE_LEFT,
    KNEE_RIGHT,
    SHOULDER_LEFT,
    SHOULDER_RIGHT,
    SPINE_BASE,
    SPINE_SHOULDER,
    WRIST_LEFT,
    WRIST_RIGHT,
)

Joint = Tuple[float, float, float, float]

ARTICULATION_NAMES: Tuple[str, ...] = ("SL", "EL", "SR", "ER", "HL", "KL", "HR", "KR")

# Relevant Kinect v2 joint indices checked for duplicate-packet detection
_RELEVANT_JOINTS: Tuple[int, ...] = (
    SPINE_BASE,
    SPINE_SHOULDER,
    SHOULDER_LEFT,
    ELBOW_LEFT,
    WRIST_LEFT,
    SHOULDER_RIGHT,
    ELBOW_RIGHT,
    WRIST_RIGHT,
    HIP_LEFT,
    KNEE_LEFT,
    ANKLE_LEFT,
    HIP_RIGHT,
    KNEE_RIGHT,
    ANKLE_RIGHT,
)

# Ball joints: (slot_idx, parent_joint, child_joint)
_BALL_SPECS: Tuple[Tuple[int, int, int], ...] = (
    (0, SHOULDER_LEFT, ELBOW_LEFT),
    (2, SHOULDER_RIGHT, ELBOW_RIGHT),
    (4, HIP_LEFT, KNEE_LEFT),
    (6, HIP_RIGHT, KNEE_RIGHT),
)

# Hinge joints: (slot_idx, proximal_joint, vertex_joint, distal_joint)
_HINGE_SPECS: Tuple[Tuple[int, int, int, int], ...] = (
    (1, SHOULDER_LEFT, ELBOW_LEFT, WRIST_LEFT),
    (3, SHOULDER_RIGHT, ELBOW_RIGHT, WRIST_RIGHT),
    (5, HIP_LEFT, KNEE_LEFT, ANKLE_LEFT),
    (7, HIP_RIGHT, KNEE_RIGHT, ANKLE_RIGHT),
)


@dataclass(frozen=True)
class EnergyMeterSnapshot:
    """Instantaneous smoothed readout across the 8 Legacy Lab energy articulations."""

    energy_factor: float
    arms_energy: float
    legs_energy: float
    mean_rad_s: float
    per_joint: Tuple[float, ...]
    per_joint_rad_s: Tuple[float, ...]

    @property
    def percent(self) -> int:
        return int(round(max(0.0, min(1.5, self.energy_factor)) * 100.0))


_ZERO_SNAPSHOT = EnergyMeterSnapshot(
    energy_factor=0.0,
    arms_energy=0.0,
    legs_energy=0.0,
    mean_rad_s=0.0,
    per_joint=(0.0,) * 8,
    per_joint_rad_s=(0.0,) * 8,
)


def _unit3(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < 1e-5 or not math.isfinite(n):
        return None
    return v / n


def _torso_basis(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds an orthonormal (right, up, forward) torso basis from SpineBase/SpineShoulder/Shoulders."""
    u_up = _unit3(pts[SPINE_SHOULDER] - pts[SPINE_BASE])
    if u_up is None:
        u_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    sh_vec = pts[SHOULDER_RIGHT] - pts[SHOULDER_LEFT]
    sh_proj = sh_vec - float(np.dot(sh_vec, u_up)) * u_up
    u_right = _unit3(sh_proj)
    if u_right is None:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u_up[0])) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_right = _unit3(np.cross(u_up, alt))
        if u_right is None:
            u_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_fwd = np.cross(u_right, u_up)
    u_fwd_unit = _unit3(u_fwd)
    if u_fwd_unit is None:
        u_fwd_unit = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return u_right, u_up, u_fwd_unit


class ArticulationEnergyMeter:
    """
    Stateful 8-articulation angular-speed energy meter for preview diagnostics and calibration.

    Handles duplicate frames gracefully (e.g., 60 Hz UI preview reading 30 Hz AI poses) so
    derivative estimates stay anchored to the real skeleton update cadence.
    """

    # 100 % = every articulation at 6 rad/s. On a 2026-12-30 recording (one dancer) light arm moves read ~27 % and
    # fast ones ~53 %; at the former 4.5 rad/s they read 36 % and 68 %. The tick keeps its 1.8 rad/s.
    REF_OMEGA_RAD_S: float = 6.0
    SWEAT_THRESHOLD: float = 0.56  # 3.4 rad/s
    STILL_THRESHOLD: float = 0.09  # 0.54 rad/s
    PERFECT_THRESHOLD: float = 0.30
    SMOOTH_TAU_S: float = 0.22
    DECAY_TAU_S: float = 0.25
    MAX_OMEGA_RAD_S: float = 18.0
    MIN_CONF: float = 0.38      # what the game takes as Tracked: legs filled in by the body model (0.32-0.35) do not count
    DUPLICATE_EPS_M: float = 1e-7
    DUPLICATE_HOLD_S: float = 0.15
    MIN_DT_S: float = 0.008
    MAX_DT_S: float = 0.20

    def __init__(self) -> None:
        self._prev_ball: Optional[list[Optional[np.ndarray]]] = None
        self._prev_hinge: Optional[list[Optional[float]]] = None
        self._prev_raw: Optional[np.ndarray] = None
        self._last_pose_t: Optional[float] = None
        self._last_call_t: Optional[float] = None
        self._omega_ema = np.zeros(8, dtype=np.float64)
        self._snapshot: EnergyMeterSnapshot = _ZERO_SNAPSHOT

    @property
    def snapshot(self) -> EnergyMeterSnapshot:
        return self._snapshot

    def reset(self) -> None:
        self._prev_ball = None
        self._prev_hinge = None
        self._prev_raw = None
        self._last_pose_t = None
        self._last_call_t = None
        self._omega_ema[:] = 0.0
        self._snapshot = _ZERO_SNAPSHOT

    def _build_snapshot(self) -> EnergyMeterSnapshot:
        rad_s = tuple(float(x) for x in self._omega_ema)
        norm = tuple(min(1.5, max(0.0, float(x) / self.REF_OMEGA_RAD_S)) for x in self._omega_ema)
        arms = sum(norm[:4]) * 0.25
        legs = sum(norm[4:]) * 0.25
        total = sum(norm) * 0.125
        mean_w = float(self._omega_ema.mean())
        self._snapshot = EnergyMeterSnapshot(
            energy_factor=total,
            arms_energy=arms,
            legs_energy=legs,
            mean_rad_s=mean_w,
            per_joint=norm,
            per_joint_rad_s=rad_s,
        )
        return self._snapshot

    def _decay(self, dt: float) -> EnergyMeterSnapshot:
        if dt > 0.0:
            self._omega_ema *= math.exp(-dt / self.DECAY_TAU_S)
            self._omega_ema[self._omega_ema < 1e-4] = 0.0
        return self._build_snapshot()

    def update(
        self,
        joints: Optional[Sequence[Joint]],
        now: Optional[float] = None,
        dt: Optional[float] = None,
    ) -> EnergyMeterSnapshot:
        """Updates the 8-articulation energy estimate from a 25-joint Kinect v2 skeleton."""
        t_now = time.perf_counter() if now is None else float(now)

        if joints is None or len(joints) < JOINT_COUNT:
            dt_decay = float(dt) if (dt is not None and dt > 0.0) else (
                max(0.0, min(0.25, t_now - self._last_call_t)) if self._last_call_t is not None else (1.0 / 30.0)
            )
            self._prev_ball = None
            self._prev_hinge = None
            self._prev_raw = None
            self._last_pose_t = None
            self._last_call_t = t_now
            return self._decay(dt_decay)

        pts = np.array([joints[i][:3] for i in range(JOINT_COUNT)], dtype=np.float64)
        conf = np.array([float(joints[i][3]) for i in range(JOINT_COUNT)], dtype=np.float64)
        raw_sig = pts[list(_RELEVANT_JOINTS)]

        # Detect duplicate pose packets (e.g., 60 Hz preview redrawing a 30 Hz AI skeleton)
        if self._prev_raw is not None and dt is None:
            max_delta = float(np.max(np.abs(raw_sig - self._prev_raw)))
            if max_delta < self.DUPLICATE_EPS_M:
                since_pose = (t_now - self._last_pose_t) if self._last_pose_t is not None else 0.0
                dt_call = (t_now - self._last_call_t) if self._last_call_t is not None else 0.0
                self._last_call_t = t_now
                if since_pose > self.DUPLICATE_HOLD_S and dt_call > 0.0:
                    return self._decay(min(0.25, dt_call))
                return self._snapshot

        # Compute current torso-local directions for ball joints & interior angles for hinge joints
        u_right, u_up, u_fwd = _torso_basis(pts)
        torso_mat = np.stack((u_right, u_up, u_fwd), axis=0)  # (3, 3): rows = local axes

        cur_ball: list[Optional[np.ndarray]] = [None] * 8
        for slot_idx, pa, ch in _BALL_SPECS:
            if conf[pa] >= self.MIN_CONF and conf[ch] >= self.MIN_CONF:
                u = _unit3(pts[ch] - pts[pa])
                if u is not None:
                    cur_ball[slot_idx] = torso_mat @ u

        cur_hinge: list[Optional[float]] = [None] * 8
        for slot_idx, p_a, p_v, p_b in _HINGE_SPECS:
            if conf[p_a] >= self.MIN_CONF and conf[p_v] >= self.MIN_CONF and conf[p_b] >= self.MIN_CONF:
                u1 = _unit3(pts[p_a] - pts[p_v])
                u2 = _unit3(pts[p_b] - pts[p_v])
                if u1 is not None and u2 is not None:
                    dot_v = max(-1.0, min(1.0, float(np.dot(u1, u2))))
                    cur_hinge[slot_idx] = math.acos(dot_v)

        if self._prev_ball is None or self._prev_hinge is None:
            self._prev_ball = cur_ball
            self._prev_hinge = cur_hinge
            self._prev_raw = raw_sig.copy()
            self._last_pose_t = t_now
            self._last_call_t = t_now
            return self._build_snapshot()

        if dt is not None:
            dt_eff = float(dt)
        elif self._last_pose_t is not None:
            dt_eff = t_now - self._last_pose_t
        else:
            dt_eff = 1.0 / 30.0

        self._prev_raw = raw_sig.copy()
        self._last_pose_t = t_now
        self._last_call_t = t_now

        if not (self.MIN_DT_S <= dt_eff <= self.MAX_DT_S):
            self._prev_ball = cur_ball
            self._prev_hinge = cur_hinge
            if dt_eff > self.MAX_DT_S:
                return self._decay(min(0.5, dt_eff))
            return self._snapshot

        omega = np.zeros(8, dtype=np.float64)
        for slot_idx, _, _ in _BALL_SPECS:
            b_cur = cur_ball[slot_idx]
            b_prev = self._prev_ball[slot_idx]
            if b_cur is not None and b_prev is not None:
                dot_v = max(-1.0, min(1.0, float(np.dot(b_cur, b_prev))))
                omega[slot_idx] = min(self.MAX_OMEGA_RAD_S, math.acos(dot_v) / dt_eff)

        for slot_idx, _, _, _ in _HINGE_SPECS:
            h_cur = cur_hinge[slot_idx]
            h_prev = self._prev_hinge[slot_idx]
            if h_cur is not None and h_prev is not None:
                omega[slot_idx] = min(self.MAX_OMEGA_RAD_S, abs(h_cur - h_prev) / dt_eff)

        alpha = 1.0 - math.exp(-dt_eff / self.SMOOTH_TAU_S)
        self._omega_ema += alpha * (omega - self._omega_ema)
        self._prev_ball = cur_ball
        self._prev_hinge = cur_hinge
        return self._build_snapshot()


__all__ = [
    "ARTICULATION_NAMES",
    "ArticulationEnergyMeter",
    "EnergyMeterSnapshot",
]
