"""
Kinect v2 / Xbox One Durango 25-Joint Body & Quaternion Orientation Builder.

Extracted from `skalitz.engine.player_slot` so Durango 25-joint kinematics, palm-roll
quaternions, and HandState classification live in a focused kinematics module.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from skalitz.kinematics.landmarks import (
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


def build_durango_body25(
    joints_20: List[Tuple[float, float, float, float]],
    world_lm: Any = None,
    norm_lm: Any = None,
    scale: float = 1.0,
    depth_gain: float = 0.78,
) -> Optional[Dict[str, Any]]:
    """
    Constructs a full Kinect v2 / Xbox One Durango 25-joint body dictionary:
      - 25 Joints in official JointType order (including Neck, SpineShoulder, HandTipL/R, ThumbL/R)
      - 25 canonical JointOrientations quaternions (qx, qy, qz, qw)
      - Torso Lean (x, y) in [-1..1] and HandState/Confidence metadata
    """
    if not joints_20 or len(joints_20) < 20:
        return None
    j20 = list(joints_20[:20])
    spine_base = j20[0]
    spine_sh = j20[2]
    head = j20[3]

    neck = (
        spine_sh[0] + 0.52 * (head[0] - spine_sh[0]),
        spine_sh[1] + 0.52 * (head[1] - spine_sh[1]),
        spine_sh[2] + 0.52 * (head[2] - spine_sh[2]),
        min(spine_sh[3], head[3]),
    )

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

    tip_l, thumb_l = _build_hand_tip_and_thumb(j20[6], j20[7], LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB, 1.0)
    tip_r, thumb_r = _build_hand_tip_and_thumb(j20[10], j20[11], RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB, -1.0)

    j25 = list(j20)
    j25[2] = neck
    j25.extend([spine_sh, tip_l, thumb_l, tip_r, thumb_r])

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
        LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB, 1.0, torso_fwd
    )
    palm_fwd_r, hstate_r, hconf_r = _compute_palm_basis_and_state(
        RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB, -1.0, torso_fwd
    )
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
    "build_durango_body25",
]
