"""
Kinect v2 / Xbox One Durango 25-Joint Body & Quaternion Orientation Builder.

The engine works on the 25 Kinect v2 joints from end to end. Neck, hand tips and thumbs are derived joints:
`refresh_derived_joints` rebuilds them from their parents (and the MediaPipe fingers) on the final skeleton, then
`build_durango_body25` adds the bone-aligned quaternions, torso lean and HandState for the JDB2 channel.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from skalitz.kinematics.landmarks import (
    JOINT_COUNT,
    SPINE_SHOULDER,
    neck_between,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_THUMB,
    LEFT_WRIST,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_THUMB,
    RIGHT_WRIST,
)

# Kinect v2 (Durango) 25-joint parent hierarchy for canonical bone-aligned JointOrientations
_DURANGO_BONE_PARENTS = {
    1: 0,    # SpineMid <- SpineBase
    20: 1,   # SpineShoulder <- SpineMid
    2: 20,   # Neck <- SpineShoulder
    3: 2,    # Head <- Neck
    4: 20,   # ShoulderLeft <- SpineShoulder
    5: 4,    # ElbowLeft <- ShoulderLeft
    6: 5,    # WristLeft <- ElbowLeft
    7: 6,    # HandLeft <- WristLeft
    21: 7,   # HandTipLeft <- HandLeft
    22: 6,   # ThumbLeft <- WristLeft
    8: 20,   # ShoulderRight <- SpineShoulder
    9: 8,    # ElbowRight <- ShoulderRight
    10: 9,   # WristRight <- ElbowRight
    11: 10,  # HandRight <- WristRight
    23: 11,  # HandTipRight <- HandRight
    24: 10,  # ThumbRight <- WristRight
    12: 0,   # HipLeft <- SpineBase
    13: 12,  # KneeLeft <- HipLeft
    14: 13,  # AnkleLeft <- KneeLeft
    15: 14,  # FootLeft <- AnkleLeft
    16: 0,   # HipRight <- SpineBase
    17: 16,  # KneeRight <- HipRight
    18: 17,  # AnkleRight <- KneeRight
    19: 18,  # FootRight <- AnkleRight
}


def _quat_from_basis(rx, ry, rz, ux, uy, uz, fx, fy, fz) -> Tuple[float, float, float, float]:
    """Converts orthonormal right(+X)/up(+Y)/forward(+Z) basis columns to unit quaternion (x, y, z, w)."""
    m00, m01, m02 = rx, ux, fx
    m10, m11, m12 = ry, uy, fy
    m20, m21, m22 = rz, uz, fz
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-8, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-8, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-8, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    inv_n = 1.0 / max(1e-8, math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    return (qx * inv_n, qy * inv_n, qz * inv_n, qw * inv_n)


def _bone_orientation_quat(
    p_xyz: Tuple[float, float, float],
    c_xyz: Tuple[float, float, float],
    ref_fwd: Tuple[float, float, float],
) -> Tuple[float, float, float, float]:
    """Builds canonical Kinect v2 bone quaternion (+Y from parent->child, +Z near ref_fwd)."""
    ux, uy, uz = c_xyz[0] - p_xyz[0], c_xyz[1] - p_xyz[1], c_xyz[2] - p_xyz[2]
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un < 1e-5:
        return (0.0, 0.0, 0.0, 1.0)
    ux /= un
    uy /= un
    uz /= un
    rx = uy * ref_fwd[2] - uz * ref_fwd[1]
    ry = uz * ref_fwd[0] - ux * ref_fwd[2]
    rz = ux * ref_fwd[1] - uy * ref_fwd[0]
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rn < 1e-4:
        alt = (1.0, 0.0, 0.0) if abs(ux) < 0.85 else (0.0, 1.0, 0.0)
        rx = uy * alt[2] - uz * alt[1]
        ry = uz * alt[0] - ux * alt[2]
        rz = ux * alt[1] - uy * alt[0]
        rn = max(1e-6, math.sqrt(rx * rx + ry * ry + rz * rz))
    rx /= rn
    ry /= rn
    rz /= rn
    fx = ry * uz - rz * uy
    fy = rz * ux - rx * uz
    fz = rx * uy - ry * ux
    return _quat_from_basis(rx, ry, rz, ux, uy, uz, fx, fy, fz)


def _quat_slerp(
    q0: Tuple[float, float, float, float],
    q1: Tuple[float, float, float, float],
    t: float,
) -> Tuple[float, float, float, float]:
    """Shortest-arc spherical linear interpolation (SLERP) between two unit quaternions."""
    t_c = max(0.0, min(1.0, float(t)))
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
    if dot < 0.0:
        x1, y1, z1, w1 = -x1, -y1, -z1, -w1
        dot = -dot
    if dot > 0.9995:
        rx = x0 + t_c * (x1 - x0)
        ry = y0 + t_c * (y1 - y0)
        rz = z0 + t_c * (z1 - z0)
        rw = w0 + t_c * (w1 - w0)
    else:
        theta = math.acos(max(-1.0, min(1.0, dot)))
        sin_t = math.sin(theta)
        s0 = math.sin((1.0 - t_c) * theta) / sin_t
        s1 = math.sin(t_c * theta) / sin_t
        rx = s0 * x0 + s1 * x1
        ry = s0 * y0 + s1 * y1
        rz = s0 * z0 + s1 * z1
        rw = s0 * w0 + s1 * w1
    inv_n = 1.0 / max(1e-8, math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw))
    return (rx * inv_n, ry * inv_n, rz * inv_n, rw * inv_n)


def _clamp_forearm_twist(
    palm_fwd: Tuple[float, float, float],
    forearm_dir: Tuple[float, float, float],
    neutral_fwd: Tuple[float, float, float],
    max_twist_rad: float = math.radians(85.0),
) -> Tuple[float, float, float]:
    """
    Constrains forearm/palm axial pronation-supination twist around `forearm_dir` to
    `+/- max_twist_rad` (default +/-85 deg) relative to `neutral_fwd`, eliminating
    physically impossible 180-deg palm flips caused by noisy finger landmarks.
    """
    fn = math.sqrt(forearm_dir[0] ** 2 + forearm_dir[1] ** 2 + forearm_dir[2] ** 2)
    if fn < 1e-4:
        return palm_fwd
    ux, uy, uz = forearm_dir[0] / fn, forearm_dir[1] / fn, forearm_dir[2] / fn

    # Project both vectors onto the plane orthogonal to forearm axis `u`
    p_ax = palm_fwd[0] * ux + palm_fwd[1] * uy + palm_fwd[2] * uz
    px, py, pz = palm_fwd[0] - p_ax * ux, palm_fwd[1] - p_ax * uy, palm_fwd[2] - p_ax * uz
    pn = math.sqrt(px * px + py * py + pz * pz)

    n_ax = neutral_fwd[0] * ux + neutral_fwd[1] * uy + neutral_fwd[2] * uz
    nx, ny, nz = neutral_fwd[0] - n_ax * ux, neutral_fwd[1] - n_ax * uy, neutral_fwd[2] - n_ax * uz
    nn = math.sqrt(nx * nx + ny * ny + nz * nz)
    if pn < 1e-4 or nn < 1e-4:
        return palm_fwd

    px, py, pz = px / pn, py / pn, pz / pn
    nx, ny, nz = nx / nn, ny / nn, nz / nn

    # Signed angle from n_perp to p_perp around u
    cos_a = max(-1.0, min(1.0, nx * px + ny * py + nz * pz))
    cx = ny * pz - nz * py
    cy = nz * px - nx * pz
    cz = nx * py - ny * px
    sin_a = cx * ux + cy * uy + cz * uz
    angle = math.atan2(sin_a, cos_a)
    if abs(angle) <= max_twist_rad:
        return palm_fwd

    # Rotate n_perp around u by clamped angle via Rodrigues' formula
    clamped = math.copysign(max_twist_rad, angle)
    ca, sa = math.cos(clamped), math.sin(clamped)
    kx = uy * nz - uz * ny
    ky = uz * nx - ux * nz
    kz = ux * ny - uy * nx
    rx = nx * ca + kx * sa
    ry = ny * ca + ky * sa
    rz = nz * ca + kz * sa
    # Recombine with original axial component and normalize
    ox = rx * pn + p_ax * ux
    oy = ry * pn + p_ax * uy
    oz = rz * pn + p_ax * uz
    on = math.sqrt(ox * ox + oy * oy + oz * oz)
    if on < 1e-5:
        return neutral_fwd
    return (ox / on, oy / on, oz / on)


class HandQuaternionSmoother:
    """
    Adaptive dt-aware SLERP filter dedicated to the 6 distal hand/wrist bones
    (WristL/R, HandL/R, HandTipL/R). Suppresses high-frequency finger-landmark
    rotation jitter when calm (`tau=55 ms`) while speeding up cleanly (`tau=18 ms`)
    during real fast wrist/hand turns.
    """

    DISTAL_HAND_JOINTS = (6, 7, 21, 10, 11, 23)
    TAU_CALM_S = 0.055
    TAU_FAST_S = 0.018
    OMEGA_CALM_RPS = 1.2
    OMEGA_FAST_RPS = 6.0

    def __init__(self) -> None:
        self._prev: Dict[int, Tuple[float, float, float, float]] = {}

    def reset(self) -> None:
        self._prev.clear()

    def smooth(
        self,
        orients: List[Tuple[float, float, float, float]],
        dt: Optional[float] = None,
    ) -> List[Tuple[float, float, float, float]]:
        if not orients or len(orients) < 25:
            return orients
        dt_eff = max(0.004, min(0.15, float(dt))) if (dt is not None and float(dt) > 0.0) else (1.0 / 30.0)
        out = list(orients)
        for j_idx in self.DISTAL_HAND_JOINTS:
            q_cur = out[j_idx]
            q_prev = self._prev.get(j_idx)
            if q_prev is None:
                self._prev[j_idx] = q_cur
                continue
            dot = abs(
                q_prev[0] * q_cur[0]
                + q_prev[1] * q_cur[1]
                + q_prev[2] * q_cur[2]
                + q_prev[3] * q_cur[3]
            )
            ang = 2.0 * math.acos(max(-1.0, min(1.0, dot)))
            omega = ang / dt_eff
            frac = max(0.0, min(1.0, (omega - self.OMEGA_CALM_RPS) / (self.OMEGA_FAST_RPS - self.OMEGA_CALM_RPS)))
            tau = self.TAU_CALM_S + frac * (self.TAU_FAST_S - self.TAU_CALM_S)
            alpha = 1.0 - math.exp(-dt_eff / tau)
            q_sm = _quat_slerp(q_prev, q_cur, alpha)
            self._prev[j_idx] = q_sm
            out[j_idx] = q_sm
        return out


_LEFT_HAND_LM = (LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)
_RIGHT_HAND_LM = (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB)


def refresh_derived_joints(
    joints: List[Tuple[float, float, float, float]],
    world_lm: Any = None,
    norm_lm: Any = None,
    scale: float = 1.0,
    depth_gain: float = 0.78,
    hands_swapped: bool = False,
) -> Optional[List[Tuple[float, float, float, float]]]:
    """
    Returns the 25 Kinect v2 joints with the derived ones rebuilt from the final skeleton:
      - Neck on the SpineShoulder->Head segment
      - HandTip 7.5 cm past the hand along the MediaPipe index/pinky direction (forearm when the fingers are unseen)
      - Thumb from the MediaPipe thumb (clamped to 5.2-10.5 cm), or a fixed offset on the hand
    """
    if not joints or len(joints) < JOINT_COUNT:
        return None
    j25 = list(joints[:JOINT_COUNT])
    neck = neck_between(j25[SPINE_SHOULDER], j25[3])

    def _build_hand_tip_and_thumb(
        wrist_j: Tuple[float, float, float, float],
        hand_j: Tuple[float, float, float, float],
        mp_wrist_idx: int,
        mp_index_idx: int,
        mp_pinky_idx: int,
        mp_thumb_idx: int,
        side_sign: float,
    ) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
        dx, dy, dz = hand_j[0] - wrist_j[0], hand_j[1] - wrist_j[1], hand_j[2] - wrist_j[2]
        hn = math.sqrt(dx * dx + dy * dy + dz * dz)
        if hn > 1e-4:
            ux, uy, uz = dx / hn, dy / hn, dz / hn
        else:
            ux, uy, uz = 0.0, -1.0, 0.0

        tip_dir = (ux, uy, uz)
        thumb_pt = None
        if world_lm is not None and norm_lm is not None and len(world_lm) > mp_thumb_idx and len(norm_lm) > mp_thumb_idx:
            mw = world_lm[mp_wrist_idx]
            mi = world_lm[mp_index_idx]
            mpk = world_lm[mp_pinky_idx]
            mt = world_lm[mp_thumb_idx]
            ni_v = min(float(getattr(norm_lm[mp_index_idx], "visibility", 1.0)), float(getattr(norm_lm[mp_index_idx], "presence", 1.0)))
            np_v = min(float(getattr(norm_lm[mp_pinky_idx], "visibility", 1.0)), float(getattr(norm_lm[mp_pinky_idx], "presence", 1.0)))
            nt_v = min(float(getattr(norm_lm[mp_thumb_idx], "visibility", 1.0)), float(getattr(norm_lm[mp_thumb_idx], "presence", 1.0)))
            if ni_v >= 0.30 or np_v >= 0.30:
                tx_w = 0.55 * (float(mi.x) - float(mw.x)) + 0.45 * (float(mpk.x) - float(mw.x))
                ty_w = 0.55 * (float(mi.y) - float(mw.y)) + 0.45 * (float(mpk.y) - float(mw.y))
                tz_w = 0.55 * (float(mi.z) - float(mw.z)) + 0.45 * (float(mpk.z) - float(mw.z))
                kx, ky, kz = -tx_w * scale, -ty_w * scale, tz_w * scale * depth_gain
                kn = math.sqrt(kx * kx + ky * ky + kz * kz)
                if kn > 0.02:
                    tip_dir = (kx / kn, ky / kn, kz / kn)
            if nt_v >= 0.25:
                kx = -(float(mt.x) - float(mw.x)) * scale
                ky = -(float(mt.y) - float(mw.y)) * scale
                kz = (float(mt.z) - float(mw.z)) * scale * depth_gain
                t_len = math.sqrt(kx * kx + ky * ky + kz * kz)
                if t_len > 1e-4:
                    clamped_t = max(0.052, min(0.105, t_len))
                    sc_t = clamped_t / t_len
                    thumb_pt = (
                        wrist_j[0] + kx * sc_t,
                        wrist_j[1] + ky * sc_t,
                        wrist_j[2] + kz * sc_t,
                        min(hand_j[3], max(0.42, nt_v)),
                    )

        hand_tip = (
            hand_j[0] + tip_dir[0] * 0.075,
            hand_j[1] + tip_dir[1] * 0.075,
            hand_j[2] + tip_dir[2] * 0.075,
            hand_j[3],
        )
        if thumb_pt is None:
            thumb_pt = (
                wrist_j[0] + dx * 0.65 + side_sign * 0.032,
                wrist_j[1] + dy * 0.65 + 0.015,
                wrist_j[2] + dz * 0.65 - 0.015,
                hand_j[3],
            )
        return hand_tip, thumb_pt

    own, other = (_LEFT_HAND_LM, _RIGHT_HAND_LM) if not hands_swapped else (_RIGHT_HAND_LM, _LEFT_HAND_LM)
    tip_l, thumb_l = _build_hand_tip_and_thumb(j25[6], j25[7], *own, 1.0)
    tip_r, thumb_r = _build_hand_tip_and_thumb(j25[10], j25[11], *other, -1.0)
    j25[2] = neck
    j25[21], j25[22], j25[23], j25[24] = tip_l, thumb_l, tip_r, thumb_r
    return j25


# BlazePose -> Kinect v2 proportions. Medians of 117 upright frontal instants of one dancer, with the engine and a real
# Kinect v2 on the same pictures (torso = SpineBase -> SpineShoulder): hip width 0.29 torso against our 0.45, SpineMid at
# 0.573 against 0.52, SpineShoulder -> Head 0.432 against 0.369. Shoulder width and torso already match.
KINECT_HIP_WIDTH = 0.65
KINECT_SPINE_MID_SHIFT = 0.053   # of SpineBase -> SpineShoulder
KINECT_HEAD_REACH = 1.17
KINECT_HIP_WIDTH_PX = 0.79       # the 2D landmarks of the preview have narrower hips than the 3D ones


def to_kinect_v2_proportions(joints: List[Tuple[float, ...]], pixels: bool = False) -> List[Tuple[float, ...]]:
    """
    The engine's 25 joints with hips, SpineMid and Head where a Kinect v2 puts them, on which the moves of the game are
    recorded and calibrated. Last step before publishing: the engine must never get its output back (it would shrink
    the hips again). Confidences, SpineBase and every other joint stay as they are; Neck follows in
    `refresh_derived_joints`. pixels: (x, y, conf) preview joints; their Head stays on the face.
    """
    if not joints or len(joints) < JOINT_COUNT:
        return joints
    out = list(joints)
    base, chest = joints[0], joints[SPINE_SHOULDER]
    axes = range(len(base) - 1)
    width = KINECT_HIP_WIDTH_PX if pixels else KINECT_HIP_WIDTH
    left, right = joints[12], joints[16]
    for i, hip in ((12, left), (16, right)):
        out[i] = tuple(0.5 * (left[k] + right[k]) + width * (hip[k] - 0.5 * (left[k] + right[k])) for k in axes) + (hip[-1],)
    out[1] = tuple(joints[1][k] + KINECT_SPINE_MID_SHIFT * (chest[k] - base[k]) for k in axes) + (joints[1][-1],)
    if pixels:
        for i in (1, 12, 16):
            out[i] = (int(round(out[i][0])), int(round(out[i][1])), out[i][2])
    else:
        out[3] = tuple(chest[k] + KINECT_HEAD_REACH * (joints[3][k] - chest[k]) for k in axes) + (joints[3][-1],)
    return out


def build_durango_body25(
    joints: List[Tuple[float, float, float, float]],
    world_lm: Any = None,
    norm_lm: Any = None,
    scale: float = 1.0,
    depth_gain: float = 0.78,
    hand_quat_smoother: Optional[HandQuaternionSmoother] = None,
    dt: Optional[float] = None,
    hands_swapped: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    hands_swapped: the engine put the arms on the other side than the network's labels, so each hand is read from the
    landmarks of the opposite label.

    Builds the JDB2 body dictionary from the engine's 25 Kinect v2 joints:
      - 25 Joints in official JointType order (derived Neck / HandTip / Thumb rebuilt by `refresh_derived_joints`)
      - 25 canonical JointOrientations quaternions (qx, qy, qz, qw)
      - Torso Lean (x, y) in [-1..1] and HandState/Confidence metadata
    """
    j25 = refresh_derived_joints(joints, world_lm=world_lm, norm_lm=norm_lm, scale=scale, depth_gain=depth_gain, hands_swapped=hands_swapped)
    if j25 is None:
        return None
    spine_base = j25[0]
    spine_sh = j25[SPINE_SHOULDER]

    sh_l, sh_r = j25[4], j25[8]
    srx, sry, srz = sh_r[0] - sh_l[0], sh_r[1] - sh_l[1], sh_r[2] - sh_l[2]
    sux, suy, suz = spine_sh[0] - spine_base[0], spine_sh[1] - spine_base[1], spine_sh[2] - spine_base[2]
    tfx = sry * suz - srz * suy
    tfy = srz * sux - srx * suz
    tfz = srx * suy - sry * sux
    tfn = math.sqrt(tfx * tfx + tfy * tfy + tfz * tfz)
    torso_fwd = (tfx / tfn, tfy / tfn, tfz / tfn) if tfn > 1e-4 else (0.0, 0.0, -1.0)

    def _compute_palm_basis_and_state(
        mp_wrist_idx: int,
        mp_index_idx: int,
        mp_pinky_idx: int,
        mp_thumb_idx: int,
        side_sign: float,
        fallback_fwd: Tuple[float, float, float],
    ) -> Tuple[Tuple[float, float, float], int, int]:
        """
        Computes real 3D palm normal (true forearm/palm roll) and Kinect v2 HandState
        (0=Unknown, 2=Open, 3=Closed, 4=Lasso) + TrackingConfidence (0=Low, 1=High)
        from MediaPipe hand landmarks (WRIST, INDEX, PINKY, THUMB).
        """
        if (
            world_lm is None
            or norm_lm is None
            or len(world_lm) <= mp_thumb_idx
            or len(norm_lm) <= mp_thumb_idx
        ):
            return fallback_fwd, 2, 1

        mw = world_lm[mp_wrist_idx]
        mi = world_lm[mp_index_idx]
        mpk = world_lm[mp_pinky_idx]
        ni_v = min(
            float(getattr(norm_lm[mp_index_idx], "visibility", 1.0)),
            float(getattr(norm_lm[mp_index_idx], "presence", 1.0)),
        )
        np_v = min(
            float(getattr(norm_lm[mp_pinky_idx], "visibility", 1.0)),
            float(getattr(norm_lm[mp_pinky_idx], "presence", 1.0)),
        )
        if max(ni_v, np_v) < 0.30:
            return fallback_fwd, 0, 0

        v_idx = (
            -(float(mi.x) - float(mw.x)) * scale,
            -(float(mi.y) - float(mw.y)) * scale,
            (float(mi.z) - float(mw.z)) * scale * depth_gain,
        )
        v_pnk = (
            -(float(mpk.x) - float(mw.x)) * scale,
            -(float(mpk.y) - float(mw.y)) * scale,
            (float(mpk.z) - float(mw.z)) * scale * depth_gain,
        )
        d_idx = math.sqrt(v_idx[0] * v_idx[0] + v_idx[1] * v_idx[1] + v_idx[2] * v_idx[2])
        d_pnk = math.sqrt(v_pnk[0] * v_pnk[0] + v_pnk[1] * v_pnk[1] + v_pnk[2] * v_pnk[2])

        palm_fwd = fallback_fwd
        if ni_v >= 0.35 and np_v >= 0.35:
            cx = (v_idx[1] * v_pnk[2] - v_idx[2] * v_pnk[1]) * side_sign
            cy = (v_idx[2] * v_pnk[0] - v_idx[0] * v_pnk[2]) * side_sign
            cz = (v_idx[0] * v_pnk[1] - v_idx[1] * v_pnk[0]) * side_sign
            cn = math.sqrt(cx * cx + cy * cy + cz * cz)
            if cn > 1e-4:
                palm_fwd = (cx / cn, cy / cn, cz / cn)

        # Estimate Kinect v2 HandState from finger extension relative to wrist
        # 2 = HandState_Open, 3 = HandState_Closed, 4 = HandState_Lasso
        if d_idx < 0.085 and d_pnk < 0.085:
            h_state = 3
        elif d_idx >= 0.105 and d_pnk < 0.72 * d_idx:
            h_state = 4
        else:
            h_state = 2
        h_conf = 1 if min(ni_v, np_v) >= 0.35 else 0
        return palm_fwd, h_state, h_conf

    def _blend_fwd(
        a: Tuple[float, float, float], b: Tuple[float, float, float], w_b: float = 0.5
    ) -> Tuple[float, float, float]:
        w_a = 1.0 - w_b
        bx = a[0] * w_a + b[0] * w_b
        by = a[1] * w_a + b[1] * w_b
        bz = a[2] * w_a + b[2] * w_b
        bn = math.sqrt(bx * bx + by * by + bz * bz)
        if bn < 1e-4:
            return a
        return (bx / bn, by / bn, bz / bn)

    palm_fwd_l, hstate_l, hconf_l = _compute_palm_basis_and_state(
        *(_LEFT_HAND_LM if not hands_swapped else _RIGHT_HAND_LM), 1.0, torso_fwd
    )
    palm_fwd_r, hstate_r, hconf_r = _compute_palm_basis_and_state(
        *(_RIGHT_HAND_LM if not hands_swapped else _LEFT_HAND_LM), -1.0, torso_fwd
    )
    # Clamp forearm/palm axial pronation-supination twist to physiological +/-85 deg
    fo_dir_l = (j25[6][0] - j25[5][0], j25[6][1] - j25[5][1], j25[6][2] - j25[5][2])
    fo_dir_r = (j25[10][0] - j25[9][0], j25[10][1] - j25[9][1], j25[10][2] - j25[9][2])
    palm_fwd_l = _clamp_forearm_twist(palm_fwd_l, fo_dir_l, torso_fwd)
    palm_fwd_r = _clamp_forearm_twist(palm_fwd_r, fo_dir_r, torso_fwd)
    wrist_fwd_l = _blend_fwd(torso_fwd, palm_fwd_l, 0.5)
    wrist_fwd_r = _blend_fwd(torso_fwd, palm_fwd_r, 0.5)

    orients: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * 25
    orients[0] = _bone_orientation_quat(j25[0][:3], j25[1][:3], torso_fwd)
    for child_idx, parent_idx in _DURANGO_BONE_PARENTS.items():
        if child_idx == 6:
            ref_f = wrist_fwd_l
        elif child_idx in (7, 21):
            ref_f = palm_fwd_l
        elif child_idx == 10:
            ref_f = wrist_fwd_r
        elif child_idx in (11, 23):
            ref_f = palm_fwd_r
        else:
            ref_f = torso_fwd
        orients[child_idx] = _bone_orientation_quat(j25[parent_idx][:3], j25[child_idx][:3], ref_f)

    if hand_quat_smoother is not None:
        orients = hand_quat_smoother.smooth(orients, dt=dt)

    lean_x = max(-1.0, min(1.0, (spine_sh[0] - spine_base[0]) / 0.35))
    lean_y = max(-1.0, min(1.0, (spine_base[2] - spine_sh[2]) / 0.35))

    return {
        "joints": j25,
        "orientations": orients,
        "lean": (lean_x, lean_y),
        "hand_left_state": hstate_l,
        "hand_right_state": hstate_r,
        "hand_left_conf": hconf_l,
        "hand_right_conf": hconf_r,
    }


__all__ = [
    "_DURANGO_BONE_PARENTS",
    "_quat_from_basis",
    "_bone_orientation_quat",
    "_quat_slerp",
    "_clamp_forearm_twist",
    "HandQuaternionSmoother",
    "refresh_derived_joints",
    "build_durango_body25",
    "to_kinect_v2_proportions",
]
