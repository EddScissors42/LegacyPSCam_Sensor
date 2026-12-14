"""
Multi-Player Slot State and Player Index Mask Compositor for Legacy PSCam Sensor.

Re-ID, plausibility filtering, duplicate pose suppression (NMS), and multi-player
association live in `sensor/player_reid.py` and are re-exported here for 100%
backwards compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from skalitz.logging_bridge import log_throttled
from skalitz.kinematics.landmarks import (
    NOSE,
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_PINKY,
    RIGHT_PINKY,
    LEFT_INDEX,
    RIGHT_INDEX,
    LEFT_THUMB,
    RIGHT_THUMB,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
    avg,
    lerp,
)
from skalitz.kinematics.pose_filters import (
    HandAnchorFilter, AdaptiveSmoother, SkeletonCalibrator,
    CameraSpaceXTracker, CameraSpaceYTracker,
    apply_camera_space_translation, apply_camera_space_y_translation, apply_slot_snap,
)
from skalitz.vision.person_lock import PersonLockController
from skalitz.kinematics.body_cache import SessionBodyCache
from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker, ArmTwoBoneIKSolver
from skalitz.vision.stereo_matcher import STEREO_MODE_DISABLED
from skalitz.vision.player_reid import (
    AppearanceSignature,
    _compare_hist_01,
    compute_signature_similarity,
    is_plausible_human_dancer,
    explain_plausibility_rejection,
    _pose_torso_geometry,
    suppress_duplicate_poses,
    extract_detection_features,
    compute_bbox_iou,
    LongTermIdentityProfile,
    MultiPlayerAssociator,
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


@dataclass
class PlayerFrame:
    """Tracking output for an individual player slot on a single video frame."""
    slot_index: int
    tracked: bool
    coasting: bool = False
    kinect_joints: Optional[List[Tuple[float, float, float, float]]] = None
    body25: Optional[Dict[str, Any]] = None
    pixel_joints: Optional[List[Tuple[int, int, float]]] = None
    pixel_hand_details: Optional[Dict[str, Any]] = None
    body_mask: Optional[np.ndarray] = None
    norm_landmarks: Any = None
    calibration_tier: str = "none"
    is_calibrated: bool = False
    center_z: float = 2.0


@dataclass
class MultiPoseFrame:
    """Unified multi-player tracking result for 1P and 2P modes."""
    players: List[Optional[PlayerFrame]] = field(default_factory=list)
    tracked_mask: int = 0
    player_index_mask: Optional[np.ndarray] = None
    active_count: int = 0

    @property
    def any_tracked(self) -> bool:
        return self.tracked_mask > 0

    @property
    def primary_player(self) -> Optional[PlayerFrame]:
        for p in self.players:
            if p is not None and p.tracked and p.kinect_joints:
                return p
        return None


class PlayerSlotState:
    """
    Independent per-player tracking pipeline state (Slot 0 = Player 1, Slot 1 = Player 2).
    Owns its own HandAnchorFilter, AdaptiveSmoother, SkeletonCalibrator, CameraSpaceXTracker,
    PersonLockController, temporal segmentation EMA, and LongTermIdentityProfile.
    """
    MASK_INTERNAL_W = 320
    MASK_INTERNAL_H = 240
    # Torso joints (room Z + forward/back lean), Elbows/Wrists (arm-thrust Z fusion) & Ankles (Stereo Auto-Pitch)
    _STEREO_TORSO_JOINTS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18)

    @staticmethod
    def _resolve_velocity_lead_ms(cfg: Optional[Dict[str, Any]]) -> float:
        """
        Enables conservative 14 ms feedforward velocity-lead ONLY for PlayStation 4 Camera @ >= 50 FPS,
        where true 60 FPS hardware pacing cuts derivative noise in half (0 ms on 30 FPS webcams/phones).
        """
        if not cfg:
            return 0.0
        if str(cfg.get("camera_mode", "")).strip().lower() != "pscam":
            return 0.0
        preset = str(cfg.get("pscam_preset", "1280x800 @ 60 FPS"))
        fps = 60
        try:
            if "@" in preset:
                fps_tok = preset.split("@", 1)[1].strip().split()[0]
                fps = int(round(float(fps_tok)))
            elif "_target_fps" in cfg:
                fps = int(round(float(cfg["_target_fps"])))
        except Exception:
            fps = 60
        if fps < 50:
            return 0.0
        return max(0.0, min(25.0, float(cfg.get("ps4_velocity_lead_ms", 14.0))))

    def __init__(
        self,
        slot_index: int,
        smoothing_alpha: float = 0.75,
        target_height_m: float = 1.75,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        self.slot_index = int(slot_index)
        self.cfg = dict(cfg) if cfg else {}
        self.hand_filter = HandAnchorFilter(hand_length=0.12)
        self.smoother = AdaptiveSmoother(
            base_alpha=smoothing_alpha,
            latency_lead_ms=self._resolve_velocity_lead_ms(self.cfg),
        )
        self.calibrator = SkeletonCalibrator(target_height_m=target_height_m, cfg=self.cfg)
        self.body_cache = SessionBodyCache()
        if bool(self.cfg.get("room_memory_enabled", True)):
            rcache = self.cfg.get("room_calibration_cache")
            if isinstance(rcache, dict) and rcache:
                rk = self.cfg.get("_room_key")
                if not rk:
                    cmode = str(self.cfg.get("camera_mode", "")).strip().lower()
                    if cmode:
                        rk = f"{cmode}:{self.cfg.get('camera_index', 0)}"
                rentry = rcache.get(rk) if rk else None
                if isinstance(rentry, dict) and "floor_y_norm" in rentry:
                    self.body_cache.seed_floor_y(rentry["floor_y_norm"])
        self.wrist_flow = WristOpticalFlowTracker()
        self.arm_ik = ArmTwoBoneIKSolver()
        self.camera_x_tracker = CameraSpaceXTracker(cfg=self.cfg)
        self.camera_y_tracker = CameraSpaceYTracker(cfg=self.cfg)
        self.person_lock = PersonLockController(cfg=self.cfg)
        self.identity_profile = LongTermIdentityProfile(slot_index=self.slot_index)
        self._seg_prob_ema: Optional[np.ndarray] = None
        self.last_norm_landmarks: Any = None
        self._warned_stereo_err: bool = False
        self._warned_seg_err: bool = False
        # Empty-room entry confirmation gate (prevents spinning fans/bedsheets from latching on 1-2 noisy frames)
        self._entry_confirm_streak: int = 0
        self._entry_prev_anchor: Optional[Tuple[float, float, float]] = None
        # Short-term knee-relative ankle/foot coasting (prevents kicking/cha-cha feet from teleporting to floor)
        self._last_leg_offsets: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], int]] = {}
        # Load-aware stereo triangulation cadence state (15 Hz under CPU load > 26 ms)
        self._stereo_tick: int = 0
        self._cached_stereo_bg_mask: Optional[np.ndarray] = None
        # Deferred mask build inputs when pose-first IPC publishing is active
        self._deferred_mask_args: Optional[tuple] = None

    @property
    def is_currently_tracked(self) -> bool:
        """True when this slot currently holds an active/coasting confirmed human dancer."""
        return (
            self.person_lock.coasting.last_joints_3d is not None
            or self.person_lock.identity.is_locked
            or self.last_norm_landmarks is not None
        )

    def reset(self, reset_identity: bool = True) -> None:
        self.calibrator.reset()
        self.body_cache.reset()
        self.wrist_flow.reset()
        self.arm_ik.reset()
        self.smoother.reset()
        self.camera_x_tracker.reset()
        self.camera_y_tracker.reset()
        self.person_lock.reset()
        self._seg_prob_ema = None
        self.last_norm_landmarks = None
        self._entry_confirm_streak = 0
        self._entry_prev_anchor = None
        self._last_leg_offsets.clear()
        self._stereo_tick = 0
        self._cached_stereo_bg_mask = None
        self._deferred_mask_args = None
        if reset_identity:
            self.identity_profile.reset()

    def reset_transient(self) -> None:
        """Resets kinematic filters after dropout expiration while preserving long-term identity memory."""
        self.wrist_flow.reset()
        self.arm_ik.reset()
        self.smoother.reset(preserve_reacquire=True)
        self.camera_x_tracker.reset()
        self.camera_y_tracker.reset()
        self.person_lock.reset(preserve_identity=True)
        self._seg_prob_ema = None
        self.last_norm_landmarks = None
        self._entry_confirm_streak = 0
        self._entry_prev_anchor = None
        self._last_leg_offsets.clear()
        self._stereo_tick = 0
        self._cached_stereo_bg_mask = None
        self._deferred_mask_args = None
        self.identity_profile.mark_missing()

    def update_config(
        self,
        smoothing_alpha: Optional[float] = None,
        target_height_m: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        if cfg is not None:
            self.cfg.update(cfg)
            self.calibrator.cfg = self.cfg
            self.camera_x_tracker.cfg = self.cfg
            self.camera_y_tracker.cfg = self.cfg
            self.person_lock.update_config(self.cfg)
            self.smoother.latency_lead_sec = max(
                0.0, min(0.030, self._resolve_velocity_lead_ms(self.cfg) / 1000.0)
            )
        if smoothing_alpha is not None:
            self.smoother.update_base_alpha(smoothing_alpha)
        if target_height_m is not None:
            self.calibrator.target_height_m = float(target_height_m)
            self.calibrator.reset()

    def handle_missing(
        self,
        dt: Optional[float],
        frame_w: int,
        frame_h: int,
        is_crowded: bool = False,
        is_two_player: bool = False,
    ) -> Optional[PlayerFrame]:
        """
        Attempts inertial coasting during transient dropouts.
        During 2-player close overlap occlusions (`is_crowded=True`), extends coasting up to
        650 ms with stronger velocity damping (0.65) so a brief arm crossover never blinks a dancer out.
        In 2-player non-crowded misses (`is_two_player=True`), bridges up to 450 ms (damping 0.70)
        to cover MediaPipe multi-pose re-detection latency without alternating player dropouts.
        """
        if is_crowded:
            is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                dt=dt,
                frame_w=frame_w,
                frame_h=frame_h,
                max_ms_override=650.0,
                damping_override=0.65,
            )
        elif is_two_player:
            is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                dt=dt,
                frame_w=frame_w,
                frame_h=frame_h,
                max_ms_override=450.0,
                damping_override=0.70,
            )
        else:
            is_coasting, c_3d, c_2d, c_mask = self.person_lock.coast(
                dt=dt, frame_w=frame_w, frame_h=frame_h
            )
        if is_coasting and c_3d and c_2d:
            cz = float(c_3d[0][2]) if len(c_3d) > 0 else 2.0
            cal_scale = float(self.calibrator.scale) if self.calibrator.is_calibrated else 1.0
            cal_dg = float(self.cfg.get("depth_gain", 0.78))
            coasting_body25 = build_durango_body25(
                c_3d,
                world_lm=None,
                norm_lm=self.last_norm_landmarks,
                scale=cal_scale,
                depth_gain=cal_dg,
            )
            return PlayerFrame(
                slot_index=self.slot_index,
                tracked=True,
                coasting=True,
                kinect_joints=c_3d,
                body25=coasting_body25,
                pixel_joints=c_2d,
                body_mask=c_mask,
                norm_landmarks=self.last_norm_landmarks,
                calibration_tier=self.calibrator.calibration_tier,
                is_calibrated=self.calibrator.is_calibrated,
                center_z=cz,
            )
        self.reset_transient()
        return None

    def process_detection(
        self,
        world_lm: Any,
        norm_lm: Any,
        seg_mask_obj: Any,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        stereo_engine: Any,
        stereo_mode: str,
        extract_joints_2d_fn: Callable,
        build_body_mask_fn: Callable,
        dt_infer: Optional[float],
        w: int,
        h: int,
        enforce_single_person_gate: bool = False,
        sample_bgr: Optional[np.ndarray] = None,
        primary_eye: str = "right",
        other_norm_lm: Any = None,
        is_crowded: bool = False,
        infer_ms_ema: Optional[float] = None,
        pipeline_latency_ms: Optional[float] = None,
        rectified_stereo: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        defer_mask: bool = False,
        segmentation_mode: str = "accurate",
    ) -> Optional[PlayerFrame]:
        """Runs the full 20-joint kinematic, calibration, smoothing, and mask pipeline for this slot."""
        if enforce_single_person_gate:
            # Empty-room temporal entry confirmation: require `entry_confirm_frames` (default 4, ~120ms)
            # of spatially coherent human detections before acquiring from untracked state.
            # Stops spinning fans & wrinkled bedsheets from flashing a skeleton before the dancer walks in.
            req_frames = max(1, int(self.cfg.get("entry_confirm_frames", 4)))
            if not self.is_currently_tracked and req_frames > 1:
                sh_l_n = norm_lm[LEFT_SHOULDER]
                sh_r_n = norm_lm[RIGHT_SHOULDER]
                sh_cx = 0.5 * (float(sh_l_n.x) + float(sh_r_n.x))
                sh_cy = 0.5 * (float(sh_l_n.y) + float(sh_r_n.y))
                sh_wn = max(0.01, math.hypot(float(sh_r_n.x) - float(sh_l_n.x), float(sh_r_n.y) - float(sh_l_n.y)))
                if self._entry_prev_anchor is not None:
                    px, py, pw = self._entry_prev_anchor
                    step = math.hypot(sh_cx - px, sh_cy - py)
                    w_ratio = sh_wn / max(1e-3, pw)
                    if step <= 0.12 and 0.55 <= w_ratio <= 1.80:
                        self._entry_confirm_streak += 1
                    else:
                        # Chaotic jumping hallucination (e.g. spinning fan blades) -> reset confirmation
                        self._entry_confirm_streak = 1
                else:
                    self._entry_confirm_streak = 1
                self._entry_prev_anchor = (sh_cx, sh_cy, sh_wn)
                if self._entry_confirm_streak < req_frames:
                    return None
                self._entry_confirm_streak = 0
                self._entry_prev_anchor = None

            gate_img = sample_bgr if sample_bgr is not None else frame_bgr
            if not self.person_lock.validate_candidate(gate_img, norm_lm, dt=dt_infer):
                return self.handle_missing(dt=dt_infer, frame_w=w, frame_h=h)

        self.last_norm_landmarks = norm_lm

        def get_joint(idx: int) -> Tuple[float, float, float, float]:
            wl = world_lm[idx]
            nl = norm_lm[idx]
            vis = getattr(nl, "visibility", 1.0)
            pres = getattr(nl, "presence", 1.0)
            conf = min(1.0, max(0.0, min(vis, pres)))
            return (float(wl.x), float(wl.y), float(wl.z), conf)

        def get_pixel(idx: int) -> Tuple[int, int, float]:
            nl = norm_lm[idx]
            px = int(nl.x * w)
            py = int(nl.y * h)
            vis = getattr(nl, "visibility", 1.0)
            pres = getattr(nl, "presence", 1.0)
            conf = min(1.0, max(0.0, min(vis, pres)))
            return (px, py, conf)

        # 1. Build Raw 20-Joint Kinect skeleton in world coordinates with Partial-Body Synthesis
        sh_l = get_joint(LEFT_SHOULDER)
        sh_r = get_joint(RIGHT_SHOULDER)
        sh_c = avg(sh_l, sh_r)
        sh_w = math.sqrt((sh_r[0] - sh_l[0]) ** 2 + (sh_r[1] - sh_l[1]) ** 2 + (sh_r[2] - sh_l[2]) ** 2)
        sh_w = max(0.28, min(0.65, sh_w))

        ear_center = avg(get_joint(LEFT_EAR), get_joint(RIGHT_EAR))
        nose = get_joint(NOSE)
        head = avg(ear_center, nose)

        raw_hip_l = get_joint(LEFT_HIP)
        raw_hip_r = get_joint(RIGHT_HIP)
        hips_visible = (raw_hip_l[3] >= 0.25 and raw_hip_r[3] >= 0.25)
        torso_len = max(0.38, sh_w * 1.35)

        if hips_visible:
            hip_l = raw_hip_l
            hip_r = raw_hip_r
            hip_center = avg(hip_l, hip_r)
        else:
            syn_hip_y = sh_c[1] + torso_len
            syn_conf = max(0.48, min(sh_l[3], sh_r[3]) * 0.85)
            hip_center = (sh_c[0], syn_hip_y, sh_c[2], syn_conf)
            lat_sign = 1.0 if (sh_l[0] - sh_r[0]) >= 0.0 else -1.0
            learned_hip_w = self.body_cache.get_hip_width()
            if learned_hip_w is not None and self.calibrator.is_calibrated:
                hip_half_w = (learned_hip_w / max(0.75, min(1.50, self.calibrator.scale))) * 0.5
            else:
                hip_half_w = sh_w * 0.38
            hip_l = (hip_center[0] + lat_sign * hip_half_w, syn_hip_y, hip_center[2], syn_conf)
            hip_r = (hip_center[0] - lat_sign * hip_half_w, syn_hip_y, hip_center[2], syn_conf)

        spine = lerp(hip_center, sh_c, 0.52)

        def get_palm_joint(idx_index: int, idx_pinky: int, idx_thumb: Optional[int] = None) -> Tuple[float, float, float, float]:
            """Synthesizes Kinect-aligned palm center from INDEX + PINKY + THUMB landmarks."""
            j_idx = get_joint(idx_index)
            pts = []
            if j_idx[3] >= 0.25:
                pts.append((j_idx, 0.42 * j_idx[3]))
            if idx_pinky < len(world_lm) and idx_pinky < len(norm_lm):
                j_pnk = get_joint(idx_pinky)
                if j_pnk[3] >= 0.25:
                    pts.append((j_pnk, 0.36 * j_pnk[3]))
            if idx_thumb is not None and idx_thumb < len(world_lm) and idx_thumb < len(norm_lm):
                j_thm = get_joint(idx_thumb)
                if j_thm[3] >= 0.28:
                    pts.append((j_thm, 0.22 * j_thm[3]))
            if pts:
                w_sum = sum(w_p for _, w_p in pts)
                if w_sum > 1e-6:
                    px = sum(p[0] * w_p for p, w_p in pts) / w_sum
                    py = sum(p[1] * w_p for p, w_p in pts) / w_sum
                    pz = sum(p[2] * w_p for p, w_p in pts) / w_sum
                    pconf = max(p[3] for p, _ in pts)
                    return (px, py, pz, pconf)
            if idx_pinky < len(world_lm) and idx_pinky < len(norm_lm):
                j_pnk = get_joint(idx_pinky)
                if j_pnk[3] > j_idx[3]:
                    return j_pnk
            return j_idx

        def get_palm_pixel(idx_index: int, idx_pinky: int) -> Tuple[int, int, float]:
            p_idx = get_pixel(idx_index)
            if idx_pinky < len(norm_lm):
                p_pnk = get_pixel(idx_pinky)
                if p_idx[2] >= 0.25 and p_pnk[2] >= 0.25:
                    w_sum = p_idx[2] + p_pnk[2]
                    wi = p_idx[2] / w_sum
                    wp = p_pnk[2] / w_sum
                    return (
                        int(round(p_idx[0] * wi + p_pnk[0] * wp)),
                        int(round(p_idx[1] * wi + p_pnk[1] * wp)),
                        max(p_idx[2], p_pnk[2]),
                    )
                if p_pnk[2] > p_idx[2]:
                    return p_pnk
            return p_idx

        raw_ank_l = get_joint(LEFT_ANKLE)
        raw_ank_r = get_joint(RIGHT_ANKLE)
        raw_knee_l = get_joint(LEFT_KNEE)
        raw_knee_r = get_joint(RIGHT_KNEE)
        # In full-body standing mode, accept fast kicking/cha-cha ankles down to 0.16 conf
        # before falling back to knee-relative coasting (prevents raised feet teleporting to floor).
        ank_thresh = 0.16 if (self.calibrator.is_calibrated and self.calibrator.calibration_tier == "full_body") else 0.25
        left_leg_visible = raw_ank_l[3] >= ank_thresh
        right_leg_visible = raw_ank_r[3] >= ank_thresh
        legs_visible = left_leg_visible and right_leg_visible

        thigh_len, calf_len = self.body_cache.get_leg_lengths(
            torso_len, scale=self.calibrator.scale if self.calibrator.is_calibrated else 1.0
        )
        syn_leg_conf = 0.35

        def _resolve_leg(side: str, is_vis: bool, hip_j, raw_knee_j, raw_ank_j, foot_mp_idx: int):
            if is_vis:
                kn = raw_knee_j
                ak = raw_ank_j
                ft = get_joint(foot_mp_idx)
                a_off = (ak[0] - kn[0], ak[1] - kn[1], ak[2] - kn[2])
                f_off = (ft[0] - ak[0], ft[1] - ak[1], ft[2] - ak[2])
                if math.sqrt(a_off[0] ** 2 + a_off[1] ** 2 + a_off[2] ** 2) <= 0.70:
                    self._last_leg_offsets[side] = (a_off, f_off, 0)
                return kn, ak, ft
            if raw_knee_j[3] >= 0.20:
                kn = raw_knee_j
                cached = self._last_leg_offsets.get(side)
                if cached is not None and cached[2] < 6:
                    a_off, f_off, miss = cached
                    # Gently decay cached knee->ankle vector toward neutral vertical calf over ~200ms
                    na_x = a_off[0] * 0.88
                    na_y = a_off[1] * 0.88 + calf_len * 0.12
                    na_z = a_off[2] * 0.88
                    self._last_leg_offsets[side] = ((na_x, na_y, na_z), f_off, miss + 1)
                    ak = (kn[0] + na_x, kn[1] + na_y, kn[2] + na_z, syn_leg_conf)
                    ft = (ak[0] + f_off[0], ak[1] + f_off[1], ak[2] + f_off[2], syn_leg_conf)
                    return kn, ak, ft
                self._last_leg_offsets.pop(side, None)
                ak = (kn[0], kn[1] + calf_len, kn[2], syn_leg_conf)
                ft = (kn[0], kn[1] + calf_len + 0.05, kn[2] - 0.12, syn_leg_conf)
                return kn, ak, ft
            self._last_leg_offsets.pop(side, None)
            kn = (hip_j[0], hip_j[1] + thigh_len, hip_j[2], syn_leg_conf)
            ak = (hip_j[0], hip_j[1] + thigh_len + calf_len, hip_j[2], syn_leg_conf)
            ft = (hip_j[0], hip_j[1] + thigh_len + calf_len + 0.05, hip_j[2] - 0.12, syn_leg_conf)
            return kn, ak, ft

        knee_l, ank_l, foot_l = _resolve_leg("left", left_leg_visible, hip_l, raw_knee_l, raw_ank_l, LEFT_FOOT_INDEX)
        knee_r, ank_r, foot_r = _resolve_leg("right", right_leg_visible, hip_r, raw_knee_r, raw_ank_r, RIGHT_FOOT_INDEX)

        raw_kinect = [
            hip_center,
            spine,
            sh_c,
            head,
            sh_l,
            get_joint(LEFT_ELBOW),
            get_joint(LEFT_WRIST),
            get_palm_joint(LEFT_INDEX, LEFT_PINKY, LEFT_THUMB),
            sh_r,
            get_joint(RIGHT_ELBOW),
            get_joint(RIGHT_WRIST),
            get_palm_joint(RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB),
            hip_l,
            knee_l,
            ank_l,
            foot_l,
            hip_r,
            knee_r,
            ank_r,
            foot_r,
        ]

        # 2. Hand Anchor Filter (adapts to dancer's learned palm length from SessionBodyCache)
        learned_hand_world = self.body_cache.get_hand_length(
            scale=self.calibrator.scale if self.calibrator.is_calibrated else 1.0,
            in_world_units=True,
        )
        anchored = self.hand_filter.apply(raw_kinect, learned_hand_length=learned_hand_world)

        # 3. Auto-calibrate height and origin (+ gentle upright scale refinement over first ~30 frames)
        ankles_in_frame = (
            legs_visible
            and raw_ank_l[3] >= 0.50
            and raw_ank_r[3] >= 0.50
            and float(norm_lm[LEFT_ANKLE].y) <= 0.96
            and float(norm_lm[RIGHT_ANKLE].y) <= 0.96
        )
        if not self.calibrator.is_calibrated or (self.calibrator.calibration_tier != "full_body" and ankles_in_frame):
            self.calibrator.calibrate(anchored, legs_visible=ankles_in_frame, hips_visible=hips_visible)
        elif ankles_in_frame:
            self.calibrator.refine_full_body_scale(anchored)
        else:
            # Posture-invariant scale refinement from learned bone lengths when ankles are occluded
            self.calibrator.refine_scale_from_composite_height(self.body_cache.get_composite_height_m())

        # 3.1 Stereo Triangulation (automatic on PS4 Camera dual sensor: Torso + Ankles + Occluded Arm Rescue + Depth Gate)
        # Under heavy CPU load (> 26 ms) once stereo baseline Z is locked, cadence sparse triangulation to 1/2 frames
        # (~15 Hz) so stereo never pushes a loaded laptop below Kinect's 30 FPS skeleton pacer.
        stereo_depths = None
        stereo_bg_mask = None
        if stereo_mode != STEREO_MODE_DISABLED and frame_left is not None and stereo_engine is not None:
            self._stereo_tick += 1
            skip_stereo_this_frame = (
                infer_ms_ema is not None
                and float(infer_ms_ema) > 26.0
                and self.calibrator.stereo_baseline_z is not None
                and (self._stereo_tick % 2 != 0)
            )
            if skip_stereo_this_frame:
                stereo_bg_mask = self._cached_stereo_bg_mask
                # Express 30 Hz wrist-only stereo triangulation (~0.10 ms, zero-copy on identity rectify):
                # keeps frontal jab/punch Z metric even while full torso + SGBM are cadenced at 15 Hz.
                try:
                    if rectified_stereo is not None:
                        rect_left_frame, rect_right_frame = rectified_stereo
                    else:
                        mono_pri = frame_bgr[:, :, 1] if (frame_left.ndim == 2 and frame_bgr.ndim == 3) else frame_bgr
                        is_left_pri = str(primary_eye or "right").strip().lower() == "left"
                        if is_left_pri:
                            rect_left_frame, rect_right_frame = stereo_engine.calibrator.rectify(mono_pri, frame_left)
                        else:
                            rect_left_frame, rect_right_frame = stereo_engine.calibrator.rectify(frame_left, mono_pri)
                    joints_2d_all = extract_joints_2d_fn(norm_lm, w, h)
                    joints_2d_wrists = {
                        j_id: joints_2d_all[j_id]
                        for j_id in (6, 10)
                        if j_id in joints_2d_all
                    }
                    if joints_2d_wrists:
                        slot_kw = {"slot_index": self.slot_index} if getattr(stereo_engine, "_supports_slot_index", False) else {}
                        stereo_depths = stereo_engine.triangulate_sparse_joints(
                            rect_left_frame,
                            rect_right_frame,
                            joints_2d_wrists,
                            primary_eye=primary_eye,
                            **slot_kw,
                        )
                except Exception:
                    stereo_depths = None
            else:
                try:
                    is_left_pri = str(primary_eye or "right").strip().lower() == "left"
                    if rectified_stereo is not None:
                        rect_left_frame, rect_right_frame = rectified_stereo
                    else:
                        mono_pri = frame_bgr[:, :, 1] if (frame_left.ndim == 2 and frame_bgr.ndim == 3) else frame_bgr
                        if is_left_pri:
                            rect_left_frame, rect_right_frame = stereo_engine.calibrator.rectify(mono_pri, frame_left)
                        else:
                            rect_left_frame, rect_right_frame = stereo_engine.calibrator.rectify(frame_left, mono_pri)
                    joints_2d_all = extract_joints_2d_fn(norm_lm, w, h)
                    joints_2d_torso = {
                        j_id: joints_2d_all[j_id]
                        for j_id in self._STEREO_TORSO_JOINTS
                        if j_id in joints_2d_all
                    }
                    slot_kw = {"slot_index": self.slot_index} if getattr(stereo_engine, "_supports_slot_index", False) else {}
                    stereo_depths = stereo_engine.triangulate_sparse_joints(
                        rect_left_frame,
                        rect_right_frame,
                        joints_2d_torso,
                        primary_eye=primary_eye,
                        **slot_kw,
                    )

                    # Dual-Eye Occluded Arm Rescue: runs ONLY when an elbow/wrist visibility dips in primary eye
                    torso_z_cands = [
                        stereo_depths[j][2]
                        for j in (0, 1, 2, 4, 8, 12, 16)
                        if stereo_depths and j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5
                    ]
                    est_player_z = (
                        float(np.median(torso_z_cands))
                        if torso_z_cands
                        else self.calibrator.stereo_baseline_z
                    )
                    if est_player_z is not None and hasattr(stereo_engine, "rescue_occluded_arm_depth"):
                        need_arm_rescue = any(
                            j_arm in joints_2d_all and 0.20 <= joints_2d_all[j_arm][2] < 0.52
                            for j_arm in (5, 6, 9, 10)
                        )
                        if need_arm_rescue:
                            rescued_arms = stereo_engine.rescue_occluded_arm_depth(
                                rect_left_frame,
                                rect_right_frame,
                                joints_2d_all,
                                stereo_depths or {},
                                parent_z_m=est_player_z,
                                primary_eye=primary_eye,
                                **slot_kw,
                            )
                            if rescued_arms:
                                if stereo_depths is None:
                                    stereo_depths = {}
                                stereo_depths.update(rescued_arms)

                    # Depth-Gated Silhouette (PS4 Camera exclusive, cadenced 10-15 Hz async worker -> <0.1 ms on main loop):
                    # Positively removes confirmed background clutter (chairs/walls behind Z + 0.65m).
                    # Never pause async SGBM when seg_mask_obj is None (PlayStation Camera — Reworked),
                    # where stereo depth IS the real player silhouette source.
                    sgbm_paused = (
                        (seg_mask_obj is not None)
                        and (infer_ms_ema is not None and float(infer_ms_ema) > 30.0)
                    )
                    sgbm_z = est_player_z if est_player_z is not None else (
                        float(self.cfg.get("baseline_z_m", 2.2)) if seg_mask_obj is None else None
                    )
                    if (
                        not sgbm_paused
                        and sgbm_z is not None
                        and bool(self.cfg.get("stereo_depth_gate_enabled", True))
                        and hasattr(stereo_engine, "compute_confirmed_background_mask_cached")
                    ):
                        base_cadence = max(1, int(self.cfg.get("stereo_depth_gate_cadence", 6)))
                        eff_cadence = (
                            max(18, base_cadence * 3)
                            if (infer_ms_ema is not None and float(infer_ms_ema) > 26.0)
                            else base_cadence
                        )
                        stereo_bg_mask = stereo_engine.compute_confirmed_background_mask_cached(
                            rect_left_frame,
                            rect_right_frame,
                            player_z_m=sgbm_z,
                            target_w=self.MASK_INTERNAL_W,
                            target_h=self.MASK_INTERNAL_H,
                            margin_m=float(self.cfg.get("stereo_depth_gate_margin_m", 0.65)),
                            cadence=eff_cadence,
                            align_to_right=(not is_left_pri),
                        )
                        self._cached_stereo_bg_mask = stereo_bg_mask
                    elif sgbm_paused:
                        self._cached_stereo_bg_mask = None
                except Exception as exc:
                    if not self._warned_stereo_err:
                        print(f"[WARN] Stereo triangulation fallback to mono: {exc}")
                        self._warned_stereo_err = True
                    stereo_depths = None
                    stereo_bg_mask = None

        # 4. Transform to Kinect v1 camera coordinate space
        # On monocular cameras (Webcam / Phone Camera without stereo), estimate smooth apparent-scale room Z
        mono_room_z = None
        if stereo_depths is None and self.calibrator.stereo_baseline_z is None:
            base_z_cfg = float(self.cfg.get("baseline_z_m", 2.2))
            mono_room_z = self.body_cache.estimate_monocular_room_z(norm_lm, base_z=base_z_cfg, dt=dt_infer)
        kinect_space = self.calibrator.transform(
            anchored, stereo_depths=stereo_depths, monocular_baseline_z=mono_room_z
        )

        # 4.05 Ephemeral per-session passive body cache + soft rigid-limb solver (< 0.2 ms)
        # Apply Pythagorean foreshortening Z-recovery on monocular cameras AND as a per-arm
        # hybrid fallback on PS4 Camera whenever stereo didn't actively correct that arm (e.g.
        # frontal arm flexes / hammer curls overlapping a plain shirt in front of the chest).
        flow_src = sample_bgr if sample_bgr is not None else frame_bgr
        self.body_cache.observe(kinect_space, norm_lm)
        self.body_cache.observe_a_pose(kinect_space, norm_lm, frame_bgr=flow_src, dt=dt_infer)
        if self.body_cache.just_locked_a_pose:
            log_throttled(
                f"apose_lock_p{self.slot_index + 1}",
                "INFO",
                "TRACKING",
                f"P{self.slot_index + 1} A-Pose Auto-Lock engaged (10 bones locked, skin_shirt_ready={self.body_cache.appearance.skin_shirt_ready}).",
                interval_s=5.0,
            )
        if self.body_cache.last_switch_detected:
            log_throttled(
                f"body_cache_switch_p{self.slot_index + 1}",
                "INFO",
                "TRACKING",
                f"P{self.slot_index + 1} dancer switch detected (>22% proportion shift) — SessionBodyCache reset.",
                interval_s=5.0,
            )
        stereo_active_arms = {
            j_idx for j_idx, corr in self.calibrator._stereo_limb_corr.items()
            if abs(corr) >= 0.015
        } if stereo_depths is not None else set()
        kinect_space = self.body_cache.constrain(
            kinect_space,
            use_monocular_z_recovery=True,
            skip_z_recovery_joints=stereo_active_arms,
        )

        # 4.07 Surgery 1: Forward-Backward PyrLK Optical Flow on Wrists + Skin/Shirt slip guard
        if bool(self.cfg.get("arm_optical_flow_enabled", True)):
            kinect_space = self.wrist_flow.refine(
                flow_src, norm_lm, kinect_space, appearance=self.body_cache.appearance
            )

        # 4.08 Surgery 2: Analytical 3D 2-Bone Arm IK with Continuous Pole Vector (fixes broken/flipped elbows)
        if bool(self.cfg.get("arm_two_bone_ik_enabled", True)):
            kinect_space = self.arm_ik.solve(kinect_space, self.body_cache)

        # 4.1 Smooth anatomical gestures (with learned forearm, palm & foot tether + percussive punch response)
        eff_measured_lat_ms = (
            pipeline_latency_ms
            if (pipeline_latency_ms is not None and bool(self.cfg.get("adaptive_phase_lead_enabled", True)))
            else None
        )
        smoothed_kinect = self.smoother.apply(
            kinect_space,
            dt=dt_infer,
            learned_hand_length=self.body_cache.get_hand_length(),
            learned_foot_length=self.body_cache.get_foot_length(),
            learned_forearm_length=self.body_cache.get_bone_length("forearm"),
            a_pose_locked=self.body_cache.a_pose_locked,
            measured_latency_ms=eff_measured_lat_ms,
        )

        # 4.2 Apply lateral pinhole camera-space translation for dancer slot selection
        live_room_z = float(smoothed_kinect[0][2]) if smoothed_kinect else None
        live_ar = (float(w) / float(h)) if (w > 0 and h > 0) else (4.0 / 3.0)
        translated = apply_camera_space_translation(
            smoothed_kinect, norm_lm, self.camera_x_tracker, self.cfg, dt=dt_infer, room_z_m=live_room_z
        )

        # 4.3 Apply C0-continuous slot snap
        snapped = apply_slot_snap(translated, self.cfg)

        # 4.4 Apply vertical squat/floor-sit/bounce/jump pinhole camera-space translation (with Floor-Plane Lock)
        snapped = apply_camera_space_y_translation(
            snapped, norm_lm, self.camera_y_tracker, self.cfg, dt=dt_infer,
            room_z_m=live_room_z, aspect_ratio=live_ar, floor_y_norm=self.body_cache.floor_y_norm,
        )

        # 5. Build 2D pixel coordinates for preview drawing
        px_sh_l = get_pixel(LEFT_SHOULDER)
        px_sh_r = get_pixel(RIGHT_SHOULDER)
        px_sh_c = (
            int((px_sh_l[0] + px_sh_r[0]) * 0.5),
            int((px_sh_l[1] + px_sh_r[1]) * 0.5),
            min(px_sh_l[2], px_sh_r[2]),
        )
        sh_w_px = max(20, int(math.hypot(px_sh_r[0] - px_sh_l[0], px_sh_r[1] - px_sh_l[1])))

        if hips_visible:
            px_hip_l = get_pixel(LEFT_HIP)
            px_hip_r = get_pixel(RIGHT_HIP)
            px_hip_c = (
                int((px_hip_l[0] + px_hip_r[0]) * 0.5),
                int((px_hip_l[1] + px_hip_r[1]) * 0.5),
                min(px_hip_l[2], px_hip_r[2]),
            )
        else:
            syn_px_y = min(h - 2, int(px_sh_c[1] + sh_w_px * 1.35))
            px_hip_c = (px_sh_c[0], syn_px_y, px_sh_c[2])
            px_lat_sign = 1 if (px_sh_l[0] - px_sh_r[0]) >= 0 else -1
            px_hip_half = int(sh_w_px * 0.38)
            px_hip_l = (max(0, min(w - 1, px_hip_c[0] + px_lat_sign * px_hip_half)), syn_px_y, px_sh_c[2])
            px_hip_r = (max(0, min(w - 1, px_hip_c[0] - px_lat_sign * px_hip_half)), syn_px_y, px_sh_c[2])

        px_spine = (
            int(px_hip_c[0] + 0.52 * (px_sh_c[0] - px_hip_c[0])),
            int(px_hip_c[1] + 0.52 * (px_sh_c[1] - px_hip_c[1])),
            px_sh_c[2],
        )
        px_nose = get_pixel(NOSE)

        thigh_px = int(sh_w_px * 1.4)
        calf_px = int(sh_w_px * 1.3)
        if left_leg_visible:
            px_knee_l = get_pixel(LEFT_KNEE)
            px_ank_l = get_pixel(LEFT_ANKLE)
            px_foot_l = get_pixel(LEFT_FOOT_INDEX)
        elif raw_knee_l[3] >= 0.25:
            px_knee_l = get_pixel(LEFT_KNEE)
            px_ank_l = (px_knee_l[0], min(h - 2, px_knee_l[1] + calf_px), 0.35)
            px_foot_l = (px_knee_l[0], min(h - 2, px_knee_l[1] + calf_px + 10), 0.35)
        else:
            px_knee_l = (px_hip_l[0], min(h - 2, px_hip_l[1] + thigh_px), 0.35)
            px_ank_l = (px_hip_l[0], min(h - 2, px_hip_l[1] + thigh_px + calf_px), 0.35)
            px_foot_l = (px_hip_l[0], min(h - 2, px_hip_l[1] + thigh_px + calf_px + 10), 0.35)

        if right_leg_visible:
            px_knee_r = get_pixel(RIGHT_KNEE)
            px_ank_r = get_pixel(RIGHT_ANKLE)
            px_foot_r = get_pixel(RIGHT_FOOT_INDEX)
        elif raw_knee_r[3] >= 0.25:
            px_knee_r = get_pixel(RIGHT_KNEE)
            px_ank_r = (px_knee_r[0], min(h - 2, px_knee_r[1] + calf_px), 0.35)
            px_foot_r = (px_knee_r[0], min(h - 2, px_knee_r[1] + calf_px + 10), 0.35)
        else:
            px_knee_r = (px_hip_r[0], min(h - 2, px_hip_r[1] + thigh_px), 0.35)
            px_ank_r = (px_hip_r[0], min(h - 2, px_hip_r[1] + thigh_px + calf_px), 0.35)
            px_foot_r = (px_hip_r[0], min(h - 2, px_hip_r[1] + thigh_px + calf_px + 10), 0.35)

        pixel_joints = [
            px_hip_c,
            px_spine,
            px_sh_c,
            px_nose,
            px_sh_l,
            get_pixel(LEFT_ELBOW),
            get_pixel(LEFT_WRIST),
            get_palm_pixel(LEFT_INDEX, LEFT_PINKY),
            px_sh_r,
            get_pixel(RIGHT_ELBOW),
            get_pixel(RIGHT_WRIST),
            get_palm_pixel(RIGHT_INDEX, RIGHT_PINKY),
            px_hip_l,
            px_knee_l,
            px_ank_l,
            px_foot_l,
            px_hip_r,
            px_knee_r,
            px_ank_r,
            px_foot_r,
        ]

        pixel_joints = self.hand_filter.apply_pixel(pixel_joints)
        pixel_joints = self.smoother.apply_pixel(pixel_joints, frame_w=w, frame_h=h, dt=dt_infer)

        # 6. Build 320x240 player silhouette mask (or defer until after pose-first IPC publish)
        mw, mh = self.MASK_INTERNAL_W, self.MASK_INTERNAL_H
        cz_for_mask = float(snapped[0][2]) if len(snapped) > 0 else 2.0
        color_ref_bgr = sample_bgr if sample_bgr is not None else frame_bgr
        if defer_mask:
            self._deferred_mask_args = (
                seg_mask_obj,
                norm_lm,
                mw,
                mh,
                build_body_mask_fn,
                other_norm_lm,
                is_crowded,
                stereo_bg_mask,
                segmentation_mode,
                stereo_engine,
                cz_for_mask,
                color_ref_bgr,
            )
            body_mask = None
        else:
            self._deferred_mask_args = None
            body_mask = self._build_player_mask(
                seg_mask_obj=seg_mask_obj,
                norm_lm=norm_lm,
                mw=mw,
                mh=mh,
                build_body_mask_fn=build_body_mask_fn,
                other_norm_lm=other_norm_lm,
                is_crowded=is_crowded,
                stereo_bg_mask=stereo_bg_mask,
                segmentation_mode=segmentation_mode,
                stereo_engine=stereo_engine,
                ref_z_m=cz_for_mask,
                frame_bgr=color_ref_bgr,
            )

        snapped, pixel_joints, body_mask = self.person_lock.record_valid_frame(
            snapped, pixel_joints, body_mask, norm_landmarks=norm_lm, dt=dt_infer
        )

        cz = float(snapped[0][2]) if len(snapped) > 0 else 2.0
        cal_scale = float(self.calibrator.scale) if self.calibrator.is_calibrated else 1.0
        cal_dg = float(self.cfg.get("depth_gain", 0.78))
        body25 = build_durango_body25(
            snapped,
            world_lm=world_lm,
            norm_lm=norm_lm,
            scale=cal_scale,
            depth_gain=cal_dg,
        )
        pixel_hand_details = {
            "left": {
                "index": get_pixel(LEFT_INDEX),
                "pinky": get_pixel(LEFT_PINKY),
                "thumb": get_pixel(LEFT_THUMB),
                "state": int(body25.get("hand_left_state", 2)) if body25 else 2,
                "conf": int(body25.get("hand_left_conf", 1)) if body25 else 1,
            },
            "right": {
                "index": get_pixel(RIGHT_INDEX),
                "pinky": get_pixel(RIGHT_PINKY),
                "thumb": get_pixel(RIGHT_THUMB),
                "state": int(body25.get("hand_right_state", 2)) if body25 else 2,
                "conf": int(body25.get("hand_right_conf", 1)) if body25 else 1,
            },
        }
        return PlayerFrame(
            slot_index=self.slot_index,
            tracked=True,
            coasting=False,
            kinect_joints=snapped,
            body25=body25,
            pixel_joints=pixel_joints,
            pixel_hand_details=pixel_hand_details,
            body_mask=body_mask,
            norm_landmarks=norm_lm,
            calibration_tier=self.calibrator.calibration_tier,
            is_calibrated=self.calibrator.is_calibrated,
            center_z=cz,
        )

    def finalize_deferred_mask(self, pf: Optional[PlayerFrame]) -> Optional[PlayerFrame]:
        """
        Completes the 320x240 silhouette mask after pose-first IPC publishing so mask
        morphology/connected-components never delay skeleton delivery to the game.
        """
        args = self._deferred_mask_args
        self._deferred_mask_args = None
        if pf is None or args is None:
            return pf
        (
            seg_mask_obj,
            norm_lm,
            mw,
            mh,
            build_body_mask_fn,
            other_norm_lm,
            is_crowded,
            stereo_bg_mask,
            segmentation_mode,
            stereo_engine,
            cz_for_mask,
            color_ref_bgr,
        ) = args
        body_mask = self._build_player_mask(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            stereo_bg_mask=stereo_bg_mask,
            segmentation_mode=segmentation_mode,
            stereo_engine=stereo_engine,
            ref_z_m=cz_for_mask,
            frame_bgr=color_ref_bgr,
        )
        pf.body_mask = body_mask
        if body_mask is not None:
            self.person_lock.coasting.last_mask = body_mask.copy()
        return pf

    _ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    _ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    _ELLIPSE_9X9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    _ELLIPSE_15X15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    FAST_MASK_W = 80
    FAST_MASK_H = 60
    ACCURATE_CD_MASK_W = 160
    ACCURATE_CD_MASK_H = 120

    def _build_color_depth_silhouette(
        self,
        frame_bgr: np.ndarray,
        norm_lm: Any,
        mw: int,
        mh: int,
        build_body_mask_fn: Callable,
        *,
        stereo_engine: Any = None,
        stereo_bg_mask: Optional[np.ndarray] = None,
        other_norm_lm: Any = None,
        is_crowded: bool = False,
        ref_z_m: float = 2.0,
        is_fast: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Real tight body silhouette for backends without a neural segmentation tensor (e.g. RTMPose):
        combines HSV clothing/skin backprojection sampled inside the dancer's core body with
        PS4 stereo depth foreground inside a tight clothing/hair margin (no Yeti bloat).
        Runs at 80x60 (INTER_NEAREST retro pixelated) in Fast mode and 160x120 (smooth linear
        upscale to 320x240) in Accurate mode.
        """
        if frame_bgr is None or frame_bgr.ndim != 3 or norm_lm is None:
            return None
        if is_fast:
            fw, fh = min(self.FAST_MASK_W, mw), min(self.FAST_MASK_H, mh)
            env_kernel = self._ELLIPSE_5X5   # +2px at 80x60 (~8px at 320x240: tight clothes/hair margin)
            inner_kernel = self._ELLIPSE_3X3
            bg_kernel = self._ELLIPSE_9X9
        else:
            fw, fh = min(self.ACCURATE_CD_MASK_W, mw), min(self.ACCURATE_CD_MASK_H, mh)
            env_kernel = self._ELLIPSE_9X9   # +4px at 160x120 (~8px at 320x240: same tight physical margin)
            inner_kernel = self._ELLIPSE_5X5
            bg_kernel = self._ELLIPSE_15X15

        anat_low = build_body_mask_fn(norm_lm, fw, fh)
        anat_area = int(np.count_nonzero(anat_low)) if anat_low is not None else 0
        if anat_low is None or anat_area < 12:
            return None

        small_bgr = cv2.resize(frame_bgr, (fw, fh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)

        # Tight clothing/hair envelope + surrounding room background ring
        env_low = cv2.dilate(anat_low, env_kernel, iterations=1)
        inner_env = cv2.dilate(anat_low, inner_kernel, iterations=1)
        margin_mask = (env_low >= 64) & (anat_low < 64)
        bg_ring = cv2.bitwise_and(cv2.dilate(env_low, bg_kernel, iterations=1), cv2.bitwise_not(env_low))

        fg_hist = cv2.calcHist([hsv], [0, 1], anat_low, [18, 16], [0, 180, 0, 256])
        cv2.normalize(fg_hist, fg_hist, 0, 255, cv2.NORM_MINMAX)
        bp_fg = cv2.calcBackProject([hsv], [0, 1], fg_hist, [0, 180, 0, 256], 1).astype(np.int16)

        if int(np.count_nonzero(bg_ring)) >= 30:
            bg_hist = cv2.calcHist([hsv], [0, 1], bg_ring, [18, 16], [0, 180, 0, 256])
            cv2.normalize(bg_hist, bg_hist, 0, 255, cv2.NORM_MINMAX)
            bp_bg = cv2.calcBackProject([hsv], [0, 1], bg_hist, [0, 180, 0, 256], 1).astype(np.int16)
            color_diff = bp_fg - bp_bg
            color_fg = margin_mask & (bp_fg >= 36) & (color_diff >= 28)
            color_strong = margin_mask & (bp_fg >= 56) & (color_diff >= 58)
        else:
            color_fg = margin_mask & (bp_fg >= 48)
            color_strong = margin_mask & (bp_fg >= 84)

        # Fuse with PS4 stereo depth foreground (tight intersection in outer margin prevents bloat)
        stereo_fg_bool = None
        if stereo_engine is not None and hasattr(stereo_engine, "extract_depth_foreground_mask"):
            try:
                s_fg = stereo_engine.extract_depth_foreground_mask(
                    target_w=fw, target_h=fh, ref_z_m=ref_z_m, pixelated_grid=None
                )
                if s_fg is not None:
                    s_in_env = (s_fg >= 64) & (env_low >= 64)
                    if int(np.count_nonzero(s_in_env)) >= max(10, anat_area // 4):
                        stereo_fg_bool = s_in_env
            except Exception:
                stereo_fg_bool = None

        if stereo_fg_bool is not None:
            outer_keep = (
                (stereo_fg_bool & color_fg)
                | (stereo_fg_bool & (inner_env >= 64))
                | color_strong
            )
        else:
            outer_keep = color_fg

        # Carve confirmed stereo background out of the outer margin
        if stereo_bg_mask is not None:
            bg_m = stereo_bg_mask
            if bg_m.shape[0] != fh or bg_m.shape[1] != fw:
                bg_m = cv2.resize(bg_m, (fw, fh), interpolation=cv2.INTER_NEAREST)
            outer_keep = outer_keep & (bg_m < 128)

        combined = np.where((anat_low >= 64) | outer_keep, np.uint8(255), np.uint8(0))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self._ELLIPSE_3X3)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self._ELLIPSE_3X3)

        # Keep only components anchored to the core body (eliminates stray speckles)
        num_labels, labels, _stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        if num_labels > 2:
            core_labels = np.unique(labels[anat_low >= 64])
            core_labels = core_labels[core_labels > 0]
            if core_labels.size > 0:
                combined = np.where(np.isin(labels, core_labels), np.uint8(255), np.uint8(0))

        # 2P anti-swallow split when dancers overlap
        if is_crowded and other_norm_lm is not None and norm_lm is not None:
            my_cx = 0.5 * (float(norm_lm[LEFT_SHOULDER].x) + float(norm_lm[RIGHT_SHOULDER].x))
            ot_cx = 0.5 * (float(other_norm_lm[LEFT_SHOULDER].x) + float(other_norm_lm[RIGHT_SHOULDER].x))
            split_x = int(round(0.5 * (my_cx + ot_cx) * fw))
            if my_cx < ot_cx and 0 <= split_x < fw:
                combined[:, split_x:] = 0
            elif my_cx > ot_cx and 0 < split_x <= fw:
                combined[:, :split_x] = 0

        # Light temporal EMA at native grid resolution to eliminate edge flicker
        prob_cur = (combined > 0).astype(np.float32)
        if self._seg_prob_ema is None or self._seg_prob_ema.shape != prob_cur.shape:
            self._seg_prob_ema = prob_cur.copy()
        else:
            cv2.addWeighted(prob_cur, 0.78, self._seg_prob_ema, 0.22, 0.0, dst=self._seg_prob_ema)

        if is_fast:
            low_bin = np.where(self._seg_prob_ema >= 0.45, np.uint8(255), np.uint8(0))
            return cv2.resize(low_bin, (mw, mh), interpolation=cv2.INTER_NEAREST)

        up = cv2.resize(self._seg_prob_ema, (mw, mh), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (3, 3), 0)
        return np.where(up >= 0.48, np.uint8(255), np.uint8(0))

    def _build_player_mask(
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
        stereo_engine: Any = None,
        ref_z_m: float = 2.0,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Dispatches between ultra-light retro pixelated Fast silhouette, PS4 color+depth mask, and full-detail Accurate cutout."""
        is_fast = str(segmentation_mode).strip().lower() == "fast"

        # When running PlayStation Camera — Reworked (RTMPose without a neural seg tensor),
        # build a real full-body silhouette from HSV clothing/skin color + PS4 stereo depth.
        if (
            seg_mask_obj is None
            and bool(self.cfg.get("pscam_reworked_enabled", False))
            and frame_bgr is not None
            and norm_lm is not None
        ):
            try:
                cd_mask = self._build_color_depth_silhouette(
                    frame_bgr=frame_bgr,
                    norm_lm=norm_lm,
                    mw=mw,
                    mh=mh,
                    build_body_mask_fn=build_body_mask_fn,
                    stereo_engine=stereo_engine,
                    stereo_bg_mask=stereo_bg_mask,
                    other_norm_lm=other_norm_lm,
                    is_crowded=is_crowded,
                    ref_z_m=ref_z_m,
                    is_fast=is_fast,
                )
                if cd_mask is not None and int(np.count_nonzero(cd_mask)) >= 80:
                    return cd_mask
            except Exception:
                pass

        if is_fast:
            return self._build_fast_pixelated_mask(
                seg_mask_obj=seg_mask_obj,
                norm_lm=norm_lm,
                mw=mw,
                mh=mh,
                build_body_mask_fn=build_body_mask_fn,
                other_norm_lm=other_norm_lm,
                is_crowded=is_crowded,
            )
        return self._build_exact_player_mask(
            seg_mask_obj=seg_mask_obj,
            norm_lm=norm_lm,
            mw=mw,
            mh=mh,
            build_body_mask_fn=build_body_mask_fn,
            other_norm_lm=other_norm_lm,
            is_crowded=is_crowded,
            stereo_bg_mask=stereo_bg_mask,
        )

    def _build_fast_pixelated_mask(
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

                # Lightweight 2P anti-swallow split at 80x60 when dancers overlap
                if is_crowded and other_norm_lm is not None and norm_lm is not None:
                    my_cx = 0.5 * (float(norm_lm[LEFT_SHOULDER].x) + float(norm_lm[RIGHT_SHOULDER].x))
                    ot_cx = 0.5 * (float(other_norm_lm[LEFT_SHOULDER].x) + float(other_norm_lm[RIGHT_SHOULDER].x))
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

    def _build_exact_player_mask(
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
                    anchor_labels = set()
                    if norm_lm is not None:
                        for lm in norm_lm:
                            vis = float(getattr(lm, "visibility", 1.0))
                            pres = float(getattr(lm, "presence", 1.0))
                            if min(vis, pres) < 0.25:
                                continue
                            lx = int(round(float(lm.x) * (mw - 1)))
                            ly = int(round(float(lm.y) * (mh - 1)))
                            if 0 <= lx < mw and 0 <= ly < mh:
                                y0, y1 = max(0, ly - 4), min(mh, ly + 5)
                                x0, x1 = max(0, lx - 4), min(mw, lx + 5)
                                patch = labels[y0:y1, x0:x1]
                                for lbl in np.unique(patch):
                                    if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] >= 12:
                                        anchor_labels.add(int(lbl))

                    if anchor_labels:
                        filtered = np.zeros((mh, mw), dtype=np.uint8)
                        for lbl in anchor_labels:
                            filtered[labels == lbl] = 255
                        neural_mask = filtered
                    else:
                        areas = stats[1:, cv2.CC_STAT_AREA]
                        best_lbl = int(np.argmax(areas)) + 1
                        if int(areas[best_lbl - 1]) >= 60:
                            neural_mask = np.where(labels == best_lbl, np.uint8(255), np.uint8(0))

                my_anat_cache = None
                if neural_mask is not None and norm_lm is not None:
                    nz_ys = np.nonzero(neural_mask)[0]
                    if nz_ys.size >= 60:
                        ny_min = int(nz_ys.min())
                        ny_max = int(nz_ys.max())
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

                # 2P Anti-Swallow Isolation: when two dancers touch/overlap (is_crowded=True), MediaPipe's
                # neural segmentation can merge both bodies into one connected component. Carve out pixels
                # that belong exclusively to the other player's anatomical envelope and lie outside ours.
                if is_crowded and neural_mask is not None and other_norm_lm is not None and norm_lm is not None:
                    my_anat = my_anat_cache if my_anat_cache is not None else build_body_mask_fn(norm_lm, mw, mh)
                    other_anat = build_body_mask_fn(other_norm_lm, mw, mh)
                    if my_anat is not None and other_anat is not None:
                        my_keep = cv2.dilate(my_anat, self._ELLIPSE_15X15, iterations=1)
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


def compose_player_index_mask(
    players: List[Optional[PlayerFrame]],
    width: int = 320,
    height: int = 240,
) -> Optional[np.ndarray]:
    """
    Composes a single 320x240 uint8 player index mask for Kinect JMI2 shared memory:
      - 0 = Background
      - 1 = Player 1 (Slot 0)
      - 2 = Player 2 (Slot 1)
    When both players overlap, the player closer to the camera (smaller `center_z`) overwrites the farther one.
    """
    active = [p for p in players if p is not None and p.tracked and p.body_mask is not None]
    if not active:
        return None

    combined = np.zeros((height, width), dtype=np.uint8)
    ordered = sorted(active, key=lambda p: float(p.center_z), reverse=True)
    for p in ordered:
        p_idx = int(p.slot_index) + 1  # 1 for Slot 0, 2 for Slot 1
        m = p.body_mask
        if m.shape[0] != height or m.shape[1] != width:
            m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        combined[m >= 64] = p_idx

    return combined


__all__ = [
    "AppearanceSignature",
    "_compare_hist_01",
    "compute_signature_similarity",
    "is_plausible_human_dancer",
    "explain_plausibility_rejection",
    "_pose_torso_geometry",
    "suppress_duplicate_poses",
    "extract_detection_features",
    "compute_bbox_iou",
    "LongTermIdentityProfile",
    "MultiPlayerAssociator",
    "PlayerFrame",
    "MultiPoseFrame",
    "PlayerSlotState",
    "compose_player_index_mask",
]
