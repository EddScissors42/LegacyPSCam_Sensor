"""
Skalitz Tracking Engine — Kinematic Filtering & Hand-Anchor Module.

Provides Hand Anchor Extrapolation (HandAnchorFilter) and dt-invariant
2nd-order Holt-One-Euro Kinematic Smoothing (AdaptiveSmoother).
Metric calibration and camera-space trackers live in `sensor.calibration`
and are re-exported here for backwards compatibility.
"""
from __future__ import annotations

import math
import time
from typing import Optional

from skalitz.kinematics.calibration import (
    cutoff_alpha as _cal_cutoff_alpha,
    dt_adjusted_alpha as _cal_dt_adjusted_alpha,
    SkeletonCalibrator,
    CameraSpaceXTracker,
    apply_camera_space_translation,
    CameraSpaceYTracker,
    apply_camera_space_y_translation,
    apply_slot_snap,
)

# MediaPipe 33 Landmark Constants
NOSE = 0
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Kinect v1 Skeleton Connection Pairs (for drawing and kinematic checks)
KINECT_CONNECTIONS = [
    # Torso & Head
    (0, 1),   # HipCenter -> Spine
    (1, 2),   # Spine -> ShoulderCenter
    (2, 3),   # ShoulderCenter -> Head
    # Left Arm
    (2, 4),   # ShoulderCenter -> ShoulderLeft
    (4, 5),   # ShoulderLeft -> ElbowLeft
    (5, 6),   # ElbowLeft -> WristLeft
    (6, 7),   # WristLeft -> HandLeft
    # Right Arm
    (2, 8),   # ShoulderCenter -> ShoulderRight
    (8, 9),   # ShoulderRight -> ElbowRight
    (9, 10),  # ElbowRight -> WristRight
    (10, 11), # WristRight -> HandRight
    # Left Leg
    (0, 12),  # HipCenter -> HipLeft
    (12, 13), # HipLeft -> KneeLeft
    (13, 14), # KneeLeft -> AnkleLeft
    (14, 15), # AnkleLeft -> FootLeft
    # Right Leg
    (0, 16),  # HipCenter -> HipRight
    (16, 17), # HipRight -> KneeRight
    (17, 18), # KneeRight -> AnkleRight
    (18, 19), # AnkleRight -> FootRight
]

# Extremity joints get higher responsiveness
EXTREMITY_JOINTS = {6, 7, 10, 11, 14, 15, 18, 19}


def avg(a, b):
    return tuple((a[i] + b[i]) * 0.5 for i in range(4))


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(4))


class HandAnchorFilter:
    """
    Extrapolates and anatomically guards hand positions along the forearm (elbow -> wrist) vector
    when MediaPipe finger landmarks lose confidence, over-stretch, collapse, or fold backward.
    """
    def __init__(self, hand_length=0.12):
        self.hand_length = float(hand_length)

    def apply(self, joints, learned_hand_length=None):
        # joints is list of 20 elements: (x, y, z, conf)
        out = list(joints)
        sides = [
            (5, 6, 7),   # Left: ElbowLeft, WristLeft, HandLeft
            (9, 10, 11)  # Right: ElbowRight, WristRight, HandRight
        ]
        if learned_hand_length is not None and 0.045 <= float(learned_hand_length) <= 0.16:
            eff_hand_len = float(learned_hand_length)
            min_len = max(0.04, eff_hand_len * 0.68)
            max_len = max(0.09, eff_hand_len * 1.28)
        else:
            eff_hand_len = self.hand_length
            min_len = max(0.04, eff_hand_len * 0.40)
            max_len = max(0.16, eff_hand_len * 1.35)

        for ei, wi, hi in sides:
            el = out[ei]
            wr = out[wi]
            hd = out[hi]

            # Vector from elbow to wrist
            dx = wr[0] - el[0]
            dy = wr[1] - el[1]
            dz = wr[2] - el[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)

            if dist > 0.001:
                ux = dx / dist
                uy = dy / dist
                uz = dz / dist
                extrapolated = (
                    wr[0] + ux * eff_hand_len,
                    wr[1] + uy * eff_hand_len,
                    wr[2] + uz * eff_hand_len,
                    max(hd[3], wr[3]),
                )

                # If original hand confidence is very weak (< 0.30), prefer extrapolated forearm anchor.
                # Between 0.30..0.65 (e.g. hand pressed against dark hair/head or shirt/waist), smoothly
                # blend real hand position instead of blindly shooting past the head/hip!
                hand_conf = hd[3]
                if hand_conf < 0.30:
                    out[hi] = extrapolated
                else:
                    # Guard raw hand vector against anatomical stretch/collapse or backward Z-fold
                    hdx = hd[0] - wr[0]
                    hdy = hd[1] - wr[1]
                    hdz = hd[2] - wr[2]
                    h_dist = math.sqrt(hdx * hdx + hdy * hdy + hdz * hdz)

                    clamped_hd = hd
                    if h_dist < 1e-4:
                        clamped_hd = extrapolated
                    else:
                        hux, huy, huz = hdx / h_dist, hdy / h_dist, hdz / h_dist
                        align = ux * hux + uy * huy + uz * huz
                        if h_dist < min_len or h_dist > max_len:
                            target_len = max(min_len, min(max_len, h_dist))
                            clamped_hd = (
                                wr[0] + hux * target_len,
                                wr[1] + huy * target_len,
                                wr[2] + huz * target_len,
                                max(hand_conf, wr[3] * 0.90),
                            )
                        # Pull back anatomically impossible wrist backward folds (> ~98 deg)
                        if align < -0.15:
                            pull = min(1.0, (-0.15 - align) / 0.70)
                            clamped_hd = lerp(clamped_hd, extrapolated, pull)
                        elif align < 0.20 and hand_conf < 0.60:
                            # Soft off-axis finger-overlap stabilizer (only when hand_conf is genuinely weak,
                            # preserving intentional bent-wrist poses on head/waist!)
                            soft_pull = ((0.20 - align) / 0.35) * ((0.60 - hand_conf) / 0.30) * 0.28
                            clamped_hd = lerp(clamped_hd, extrapolated, min(0.28, max(0.0, soft_pull)))

                    blend = min(1.0, max(0.0, (hand_conf - 0.30) / 0.35))
                    blended = lerp(extrapolated, clamped_hd, blend)
                    out[hi] = (blended[0], blended[1], blended[2], max(blended[3], wr[3] * 0.90))
        return out

    def apply_pixel(self, px_joints):
        """Extrapolates 2D pixel hand positions along the forearm vector."""
        out = list(px_joints)
        sides = [
            (5, 6, 7),   # Left: Elbow, Wrist, Hand
            (9, 10, 11)  # Right: Elbow, Wrist, Hand
        ]
        for ei, wi, hi in sides:
            el = out[ei]
            wr = out[wi]
            hd = out[hi]
            dx = wr[0] - el[0]
            dy = wr[1] - el[1]
            dist = math.hypot(dx, dy)
            if dist > 2:
                ux = dx / dist
                uy = dy / dist
                hand_len = max(10.0, dist * 0.35)
                extrap_x = int(round(wr[0] + ux * hand_len))
                extrap_y = int(round(wr[1] + uy * hand_len))
                extrapolated = (extrap_x, extrap_y, wr[2])
                hand_conf = hd[2]
                if hand_conf < 0.45:
                    out[hi] = extrapolated
                else:
                    blend = min(1.0, max(0.0, (hand_conf - 0.45) / 0.35))
                    blend_x = int(round(extrap_x + (hd[0] - extrap_x) * blend))
                    blend_y = int(round(extrap_y + (hd[1] - extrap_y) * blend))
                    out[hi] = (blend_x, blend_y, hd[2])
        return out


class AdaptiveSmoother:
    """
    2nd-Order Continuous-Time Adaptive Holt-One-Euro Filter (Casiez et al. + Kinect Holt trend)
    with decoupled XY / Z velocity derivatives and exact delta-time (dt) invariance.
    - Cancels alternating stationary & slow-move jitter via a low-pass filtered velocity derivative
      (`d_cutoff ~= 1.0 Hz`), cutting slow-move direction jitter by >2x for Just Dance 2021 / Legacy Lab.
    - Tracks slow, precise continuous moves (0.10-0.75 m/s) with ~10-14 ms phase lag (<0.5 Kinect frame)
      using a critically damped velocity-trend predictor while keeping strong noise rejection.
    - Tapers trend prediction cleanly to zero on abrupt stops, sharp corners, and fast punches (>2.2 m/s),
      guaranteeing <5 mm overshoot and instant high-speed responsiveness (alpha up to 0.96).
    - Guards extremities against physically impossible 1-frame limb-swap teleports and preserves
      anatomical Wrist->Hand alignment post-smoothing.
    """
    REF_DT = 1.0 / 30.0
    VEL_DEADZONE_XY = 0.032    # m/s on filtered XY velocity (crisp gentle-move entry, zero stick-slip)
    VEL_DEADZONE_Z = 0.110     # m/s on filtered Z velocity (strong monocular Z stillness clamp)
    JITTER_RADIUS_XY = 0.009   # m: tight resting hysteresis radius (prevents soft-move stick-and-snap)
    JITTER_RADIUS_Z = 0.020    # m: soft resting hysteresis radius in Z
    D_CUTOFF_XY = 1.00         # Hz: derivative low-pass cutoff for XY (strongly rejects alternating jitter)
    D_CUTOFF_Z = 0.80          # Hz: derivative LPF for Z (suppresses monocular Z force spikes -> prevents PERFECT_MALUS)
    BETA_XY = 3.30             # Hz / (m/s): +10% responsive fast-move energy with calm light-move tracking
    BETA_Z = 2.05              # Hz / (m/s): preserves coherent frontal Z energy while staying calm on noise
    TREND_GAIN_XY = 0.74       # Critically damped Holt trend gain for XY (+4% responsive fast-move energy)
    TREND_GAIN_Z = 0.30        # Conservative Holt trend gain for Z depth
    FAST_ATTACK_MPS = 2.12     # m/s: instantaneous attack threshold for body/elbow swings (-10% trigger)
    HAND_PERCUSSIVE_XY_MPS = 1.26  # m/s: coherent rapid fist-to-palm XY punch attack (-10% trigger)
    HAND_PERCUSSIVE_XY_UNCONF_MPS = 2.45  # m/s: unconfirmed 1-frame XY attack (blocks light-move twitches)
    HAND_PERCUSSIVE_Z_MPS = 1.00   # m/s: coherent frontal jab / hammer-flex Z attack (2-frame Z-coherent only!)
    FOOT_PERCUSSIVE_XY_MPS = 1.45  # m/s: coherent scissor-kick XY attack
    FOOT_PERCUSSIVE_Z_MPS = 0.85   # m/s: coherent scissor-kick & skiing foot-lift Z attack (2-frame Z-coherent only!)
    HAND_WRIST_JOINTS = {6, 7, 10, 11}
    ANKLE_FOOT_JOINTS = {14, 15, 18, 19}
    # A pose sample can occasionally jump several decimetres when MediaPipe changes
    # its landmark hypothesis (especially along monocular Z when an arm is raised or close to torso).
    # Keep XY fast swings (6.0 m/s) crisp while strictly clamping unconfirmed 1-frame monocular Z flips.
    UNCONFIRMED_LIMB_SPEED_MPS = 6.2
    CONFIRMED_LIMB_SPEED_MPS = 8.2
    UNCONFIRMED_LIMB_Z_MPS = 2.35
    CONFIRMED_LIMB_Z_MPS = 3.95
    # Output acceleration limiter (Kinect-grade physical rigidity for Legacy Lab CurrentEnergyFactor):
    # caps unconfirmed/noisy 1-frame acceleration bursts (~6.3g XY / ~3.4g Z) and enforces a physical
    # upper ceiling (~18.3g XY / ~7.1g Z) so 25-44g landmark snaps never pass while real strong whips score SUPER/PERFECT.
    MAX_OUT_ACCEL_XY_UNCONF_MPS2 = 61.5  # ~6.3g (+10%) on unconfirmed XY attacks while blocking light twitches
    MAX_OUT_ACCEL_XY_COH_MPS2 = 179.0    # ~18.3g physical ceiling on coherent fast XY swings & sharp attacks
    MAX_OUT_ACCEL_Z_UNCONF_MPS2 = 33.4   # ~3.4g cap on unconfirmed 1-frame monocular Z snaps
    MAX_OUT_ACCEL_Z_COH_MPS2 = 70.0      # ~7.1g physical ceiling on sustained coherent Z punches/kicks
    LEAD_MIN_SPEED_XY = 0.24   # m/s: zero lead below this speed (0 added stationary/slow-move jitter)
    LEAD_MIN_SPEED_Z = 0.30    # m/s: conservative Z lead threshold
    LEAD_MAX_DISP_XY = 0.045   # m: hard cap on XY feedforward projection
    LEAD_MAX_DISP_Z = 0.028    # m: hard cap on Z feedforward projection
    LEAD_FULL_FPS_DT = 0.021   # s (~47.6 FPS): full feedforward lead enabled only on true high-FPS inference
    LEAD_ZERO_FPS_DT = 0.026   # s (~38.5 FPS): auto-tapers feedforward lead to 0ms at <=38 FPS (zero sawtooth)
    LEAD_SLEW_ALPHA = 0.50     # Smooth ON/OFF slew factor for feedforward lead vector
    LEAD_MAX_STEP_XY = 0.012   # m/tick: max single-frame XY lead transition step (blocks reversal sawtooth spikes)
    LEAD_MAX_STEP_Z = 0.008    # m/tick: max single-frame Z lead transition step
    OCCLUDABLE_LIMB_JOINTS = {5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19}
    # 360° Spin Continuity (shoulder yaw angular-velocity tracker)
    SPIN_YAW_VEL_RPS = 2.2     # rad/s (~126 deg/s) triggers spin continuity
    SPIN_HOLD_MAX_S = 0.28     # seconds to hold spin continuity across back-facing phase
    # Anatomical Jerk Sharp-Attack Boost (XY only — never touches monocular Z!)
    JERK_ATTACK_XY_MPS3 = 405.0
    JERK_ATTACK_MIN_CONF = 0.65
    JERK_ATTACK_MIN_SPEED_XY = 1.35

    def __init__(self, base_alpha=0.55, alpha_fast=0.92, speed_threshold=0.15, latency_lead_ms=0.0):
        self.base_alpha = float(base_alpha)
        self.alpha_fast = float(alpha_fast)
        self.speed_threshold = float(speed_threshold)
        self.latency_lead_sec = max(0.0, min(0.030, float(latency_lead_ms) / 1000.0))
        self.prev_joints = None
        self.prev_raw_joints = None
        self.prev_vel = None
        self.prev_raw_vel = None
        self.prev_raw_acc_xy = None
        self.prev_out_vel = None
        self.trend_vel = None
        self.last_time = None
        self.prev_pixel_joints = None
        self.last_pixel_time = None
        self._entangled_arm = None
        self._entangled_anchor = None
        self._entangled_px_anchor = None
        self._entangle_unlock_streak = 0
        self._just_unlocked_arm = None
        self._last_clean_arm_offsets = {}
        self._last_clean_px_arm_offsets = {}
        self._last_tick_swapped = False
        self._kinematic_spike_joints = set()
        self._kinematic_spike_z_joints = set()
        self._spike_probe_vel = {}
        self._prev_shoulder_yaw = None
        self._yaw_vel_rps = 0.0
        self._spin_hold_sec = 0.0
        self._last_spin_active = False
        self._dt_ema = None
        self._prev_lead = None
        self._last_effective_lead_sec = 0.0
        self._last_universal_lead_sec = 0.0
        # Orthonormal local torso/shoulder basis (u_right, u_up, u_back) for yaw-aware arm anchoring
        self._torso_u_right = (1.0, 0.0, 0.0)
        self._torso_u_up = (0.0, 1.0, 0.0)
        self._torso_u_back = (0.0, 0.0, 1.0)
        self._torso_frame_ready = False
        # Standalone heavy rear-arm occlusion anchor (per-side local torso coords + damped entry velocity)
        self._last_clean_arm_local = {}
        self._last_clean_arm_vel_local = {}
        self._rear_occ_anchor = {}
        self._rear_occ_vel_local = {}
        self._rear_occ_bone_lens = {}
        self._rear_occ_age = {}
        self._rear_occ_unlock_streak = {}
        self._just_unlocked_occ_sides = set()
        # Depth-Layered Arm Crossover Coasting (Z-only layer separation during frontal wrist crossings)
        self._layer_back_side = None
        self._layer_age = 0.0
        # Post-drop / gap soft-blend (~120 ms) preventing 1-frame teleport velocity spikes on re-acquisition
        self._reacquire_from_joints = None
        self._reacquire_saved_ts = None
        self._reacquire_blend_rem = 0.0
        self._reacquire_blend_total = 0.12

    def reset(self, preserve_reacquire: bool = False):
        if preserve_reacquire and self.prev_joints is not None:
            self._reacquire_from_joints = [tuple(j) for j in self.prev_joints]
            self._reacquire_saved_ts = time.perf_counter()
        else:
            self._reacquire_from_joints = None
            self._reacquire_saved_ts = None
        self._reacquire_blend_rem = 0.0
        self.prev_joints = None
        self.prev_raw_joints = None
        self.prev_vel = None
        self.prev_raw_vel = None
        self.prev_raw_acc_xy = None
        self.prev_out_vel = None
        self.trend_vel = None
        self.last_time = None
        self.prev_pixel_joints = None
        self.last_pixel_time = None
        self._entangled_arm = None
        self._entangled_anchor = None
        self._entangled_px_anchor = None
        self._entangle_unlock_streak = 0
        self._just_unlocked_arm = None
        self._last_clean_arm_offsets = {}
        self._last_clean_px_arm_offsets = {}
        self._last_tick_swapped = False
        self._kinematic_spike_joints = set()
        self._kinematic_spike_z_joints = set()
        self._spike_probe_vel = {}
        self._prev_shoulder_yaw = None
        self._yaw_vel_rps = 0.0
        self._spin_hold_sec = 0.0
        self._last_spin_active = False
        self._dt_ema = None
        self._prev_lead = None
        self._last_effective_lead_sec = 0.0
        self._last_universal_lead_sec = 0.0
        self._torso_u_right = (1.0, 0.0, 0.0)
        self._torso_u_up = (0.0, 1.0, 0.0)
        self._torso_u_back = (0.0, 0.0, 1.0)
        self._torso_frame_ready = False
        self._last_clean_arm_local = {}
        self._last_clean_arm_vel_local = {}
        self._rear_occ_anchor = {}
        self._rear_occ_vel_local = {}
        self._rear_occ_bone_lens = {}
        self._rear_occ_age = {}
        self._rear_occ_unlock_streak = {}
        self._just_unlocked_occ_sides = set()
        self._layer_back_side = None
        self._layer_age = 0.0

    @staticmethod
    def _vec3_norm(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-6:
            return None
        inv = 1.0 / n
        return (v[0] * inv, v[1] * inv, v[2] * inv)

    @staticmethod
    def _vec3_dot(a, b) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def _vec3_cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def _update_torso_frame(self, joints, dt_sec: float) -> None:
        """
        Maintains a smooth right-handed orthonormal torso/shoulder frame `(u_right, u_up, u_back)`:
          - `u_up`: HipCenter(0) -> ShoulderCenter(2)
          - `u_right`: ShoulderLeft(4) -> ShoulderRight(8) orthogonalized against `u_up`
          - `u_back`: `u_right x u_up` (+Z = behind the dancer when facing the camera)
        """
        if len(joints) < 9:
            return
        hip_c, sh_c, sh_l, sh_r = joints[0], joints[2], joints[4], joints[8]
        raw_up = self._vec3_norm((sh_c[0] - hip_c[0], sh_c[1] - hip_c[1], sh_c[2] - hip_c[2]))
        if raw_up is None or math.sqrt(
            (sh_c[0] - hip_c[0]) ** 2 + (sh_c[1] - hip_c[1]) ** 2 + (sh_c[2] - hip_c[2]) ** 2
        ) < 0.15:
            raw_up = (0.0, 1.0, 0.0)

        sh_dx, sh_dy, sh_dz = sh_r[0] - sh_l[0], sh_r[1] - sh_l[1], sh_r[2] - sh_l[2]
        sh_3d = math.sqrt(sh_dx * sh_dx + sh_dy * sh_dy + sh_dz * sh_dz)
        raw_right = None
        if sh_3d >= 0.16 and min(sh_l[3], sh_r[3]) >= 0.45:
            d_ru = self._vec3_dot((sh_dx, sh_dy, sh_dz), raw_up)
            proj = (sh_dx - d_ru * raw_up[0], sh_dy - d_ru * raw_up[1], sh_dz - d_ru * raw_up[2])
            if math.sqrt(proj[0] ** 2 + proj[1] ** 2 + proj[2] ** 2) >= 0.10:
                raw_right = self._vec3_norm(proj)

        if raw_right is None:
            if self._torso_frame_ready:
                return
            raw_right = (1.0, 0.0, 0.0)

        if not self._torso_frame_ready:
            u_up = raw_up
            d_ru = self._vec3_dot(raw_right, u_up)
            u_right = self._vec3_norm(
                (raw_right[0] - d_ru * u_up[0], raw_right[1] - d_ru * u_up[1], raw_right[2] - d_ru * u_up[2])
            ) or (1.0, 0.0, 0.0)
            u_back = self._vec3_norm(self._vec3_cross(u_right, u_up)) or (0.0, 0.0, 1.0)
            self._torso_u_right = u_right
            self._torso_u_up = u_up
            self._torso_u_back = u_back
            self._torso_frame_ready = True
            return

        a_tf = self._dt_adjusted_alpha(0.50, dt_sec)
        blended_up = (
            self._torso_u_up[0] + a_tf * (raw_up[0] - self._torso_u_up[0]),
            self._torso_u_up[1] + a_tf * (raw_up[1] - self._torso_u_up[1]),
            self._torso_u_up[2] + a_tf * (raw_up[2] - self._torso_u_up[2]),
        )
        u_up = self._vec3_norm(blended_up) or self._torso_u_up
        blended_right = (
            self._torso_u_right[0] + a_tf * (raw_right[0] - self._torso_u_right[0]),
            self._torso_u_right[1] + a_tf * (raw_right[1] - self._torso_u_right[1]),
            self._torso_u_right[2] + a_tf * (raw_right[2] - self._torso_u_right[2]),
        )
        d_ru = self._vec3_dot(blended_right, u_up)
        u_right = self._vec3_norm(
            (blended_right[0] - d_ru * u_up[0], blended_right[1] - d_ru * u_up[1], blended_right[2] - d_ru * u_up[2])
        ) or self._torso_u_right
        u_back = self._vec3_norm(self._vec3_cross(u_right, u_up)) or self._torso_u_back
        self._torso_u_right = u_right
        self._torso_u_up = u_up
        self._torso_u_back = u_back

    def _world_to_torso(self, vec):
        return (
            self._vec3_dot(vec, self._torso_u_right),
            self._vec3_dot(vec, self._torso_u_up),
            self._vec3_dot(vec, self._torso_u_back),
        )

    def _torso_to_world(self, local):
        lr, lu, lb = local
        ur, uu, ub = self._torso_u_right, self._torso_u_up, self._torso_u_back
        return (
            lr * ur[0] + lu * uu[0] + lb * ub[0],
            lr * ur[1] + lu * uu[1] + lb * ub[1],
            lr * ur[2] + lu * uu[2] + lb * ub[2],
        )

    def _update_spin_state(self, joints, dt_sec: float) -> tuple[bool, bool]:
        """
        Tracks unwrapped shoulder yaw angular velocity to detect 360-degree spins & side profiles.
        Returns `(is_side_profile, spin_active)` in < 0.02 ms/frame.
        """
        is_side_profile = False
        if len(joints) >= 9:
            sh_l, sh_r = joints[4], joints[8]
            sh_dx = sh_r[0] - sh_l[0]
            sh_dy = sh_r[1] - sh_l[1]
            sh_dz = sh_r[2] - sh_l[2]
            sh_3d = math.sqrt(sh_dx * sh_dx + sh_dy * sh_dy + sh_dz * sh_dz)
            if sh_3d >= 0.18 and abs(sh_dx) < 0.15:
                is_side_profile = True
            if sh_3d >= 0.16 and min(sh_l[3], sh_r[3]) >= 0.35:
                yaw = math.atan2(sh_dz, sh_dx)
                if self._prev_shoulder_yaw is not None:
                    dyaw = yaw - self._prev_shoulder_yaw
                    # Wrap delta to [-pi, pi]
                    while dyaw > math.pi:
                        dyaw -= 2.0 * math.pi
                    while dyaw < -math.pi:
                        dyaw += 2.0 * math.pi
                    raw_omega = dyaw / max(1e-4, dt_sec)
                    # Reject single-frame 180-deg MediaPipe shoulder flip spikes from poisoning omega
                    if abs(dyaw) < 1.85:
                        a_w = self._cutoff_alpha(3.0, dt_sec)
                        self._yaw_vel_rps = self._yaw_vel_rps + a_w * (raw_omega - self._yaw_vel_rps)
                self._prev_shoulder_yaw = yaw
            else:
                self._yaw_vel_rps *= 0.85

        if abs(self._yaw_vel_rps) >= self.SPIN_YAW_VEL_RPS or (is_side_profile and abs(self._yaw_vel_rps) >= 1.2):
            self._spin_hold_sec = self.SPIN_HOLD_MAX_S
        else:
            self._spin_hold_sec = max(0.0, self._spin_hold_sec - dt_sec)

        spin_active = (self._spin_hold_sec > 0.0) or is_side_profile
        self._last_spin_active = spin_active
        return is_side_profile, spin_active

    def _guard_arm_entanglement(self, joints, spin_active: bool = False):
        """
        Prevents MediaPipe Left/Right arm entanglement when one arm goes behind the back
        while the other arm moves actively in front of the torso (frontal or 3/4 view):
          1. Un-swaps sudden Left<->Right arm cross-assignments (even close to torso).
          2. 3D + XY Double-Overlap Guard: catches hidden arms collapsed onto the visible
             arm in camera XY even when MediaPipe fabricates 20-30cm Z separation or fooled
             0.85+ confidence (never triggers on claps/X-cross where elbows stay 35-55cm apart).
          3. Parallel-Forearm Fusion Guard: catches forearms stuck parallel in the same
             direction (`dot > 0.68`) with close wrists (`< 16cm XY`) and elbows (`< 28cm XY`).
          4. Gradual Low-Conf Theft Guard: catches slow multi-frame drift of an occluded back
             arm onto the visible front arm without requiring a single-frame teleport jump.
          5. Clean-Anchor Memory & 2-Frame Hysteresis Unlock: remembers the last genuinely
             separated arm pose per side and requires 2 clean separated frames to unlock so
             the occluded arm never flickers between behind-the-back and the front arm.
        """
        self._last_tick_swapped = False
        self._just_unlocked_arm = None
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints

        def _d3(a, b):
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

        def _dxy(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        def _forearm_dot(el_l, wr_l, el_r, wr_r):
            lx, ly = wr_l[0] - el_l[0], wr_l[1] - el_l[1]
            rx, ry = wr_r[0] - el_r[0], wr_r[1] - el_r[1]
            ll = math.hypot(lx, ly)
            rl = math.hypot(rx, ry)
            if ll < 0.04 or rl < 0.04:
                return 0.0
            return (lx * rx + ly * ry) / (ll * rl)

        out = list(joints)

        # 1) Sudden Left<->Right cross-assignment un-swap (catches close-to-torso & 360-spin back-turn swaps)
        straight_cost = _d3(out[5], prev[5]) + _d3(out[6], prev[6]) + _d3(out[9], prev[9]) + _d3(out[10], prev[10])
        swapped_cost = _d3(out[5], prev[9]) + _d3(out[6], prev[10]) + _d3(out[9], prev[5]) + _d3(out[10], prev[6])
        swap_min_straight = 0.30 if spin_active else 0.38
        swap_ratio = 0.60 if spin_active else 0.48
        if straight_cost > swap_min_straight and swapped_cost < straight_cost * swap_ratio:
            out[5], out[9] = out[9], out[5]
            out[6], out[10] = out[10], out[6]
            out[7], out[11] = out[11], out[7]
            self._last_tick_swapped = True

        # 2) Compute 3D, camera-plane XY separations, forearm parallelism, and confidences
        wr_sep = _d3(out[6], out[10])
        el_sep = _d3(out[5], out[9])
        wr_sep_xy = _dxy(out[6], out[10])
        el_sep_xy = _dxy(out[5], out[9])
        f_dot = _forearm_dot(out[5], out[6], out[9], out[10])
        conf_l = min(out[5][3], out[6][3])
        conf_r = min(out[9][3], out[10][3])

        # Continuously cache clean separated arm offsets in local torso/shoulder frame (high-conf only)
        if self._entangled_arm is None and el_sep_xy >= 0.24 and wr_sep_xy >= 0.20:
            for side, sh_i, ids, c_val in (("left", 4, (5, 6, 7), conf_l), ("right", 8, (9, 10, 11), conf_r)):
                if c_val >= 0.70:
                    sh_p = out[sh_i]
                    self._last_clean_arm_offsets[side] = tuple(
                        self._world_to_torso((out[j_id][0] - sh_p[0], out[j_id][1] - sh_p[1], out[j_id][2] - sh_p[2]))
                        for j_id in ids
                    )

        def _apply_anchor(side: str, blend: float = 1.0):
            sh_i = 4 if side == "left" else 8
            ids = (5, 6, 7) if side == "left" else (9, 10, 11)
            sh = out[sh_i]
            for j_id, off in zip(ids, self._entangled_anchor, strict=False):
                dx, dy, dz = self._torso_to_world(off)
                anc = (sh[0] + dx, sh[1] + dy, sh[2] + dz, 0.28)
                if blend >= 0.99:
                    out[j_id] = anc
                else:
                    bl = lerp(out[j_id], anc, blend)
                    out[j_id] = (bl[0], bl[1], bl[2], max(out[j_id][3], 0.28))

        def _make_anchor(side: str):
            sh_i = 4 if side == "left" else 8
            ids = (5, 6, 7) if side == "left" else (9, 10, 11)
            psh = prev[sh_i]
            # Prefer prev arm pose ONLY if prev arms were cleanly separated in BOTH 3D and camera XY
            if (
                _d3(prev[5], prev[9]) >= 0.22
                and _d3(prev[6], prev[10]) >= 0.18
                and _dxy(prev[5], prev[9]) >= 0.22
                and _dxy(prev[6], prev[10]) >= 0.20
            ):
                return tuple(
                    self._world_to_torso((prev[j_id][0] - psh[0], prev[j_id][1] - psh[1], prev[j_id][2] - psh[2]))
                    for j_id in ids
                )
            # Fall back to last cached clean separated pose for this arm (handles gradual drift!)
            cached = self._last_clean_arm_offsets.get(side)
            if cached is not None:
                return cached
            sx = -1.0 if side == "left" else 1.0
            return (
                (sx * 0.08, -0.26, 0.10),   # Elbow behind/beside own shoulder (local torso frame)
                (sx * 0.02, -0.40, 0.16),   # Wrist behind lower back
                (-sx * 0.03, -0.44, 0.18),  # Hand behind lower back
            )

        def _pick_impostor_side() -> str:
            """Identifies which arm is the occluded impostor glued onto the visible front arm."""
            sh_l, sh_r = out[4], out[8]
            # Shoulder ownership (both 3D and XY): impostor is farther from own shoulder & closer to opposite
            own_l = (_d3(out[5], sh_l) - _d3(out[5], sh_r)) + 0.6 * (_dxy(out[5], sh_l) - _dxy(out[5], sh_r))
            own_r = (_d3(out[9], sh_r) - _d3(out[9], sh_l)) + 0.6 * (_dxy(out[9], sh_r) - _dxy(out[9], sh_l))
            # Confidence asymmetry + sudden jump from previous own position
            jump_l = _d3(out[6], prev[6])
            jump_r = _d3(out[10], prev[10])
            # Behind-torso Z cue: larger Z = farther behind camera/torso
            z_back_l = max(0.0, out[5][2] - out[9][2])
            z_back_r = max(0.0, out[9][2] - out[5][2])
            imp_l = own_l + 0.35 * (conf_r - conf_l) + 0.25 * (jump_l - jump_r) + 0.20 * z_back_l
            imp_r = own_r + 0.35 * (conf_l - conf_r) + 0.25 * (jump_r - jump_l) + 0.20 * z_back_r
            return "left" if imp_l >= imp_r else "right"

        sh_l, sh_r = out[4], out[8]
        torso_z_ref = out[0][2] if len(out) > 0 else 2.0
        # Frontal cross-body guard: when BOTH elbows (>6cm) and BOTH wrists (>8cm) are clearly in front
        # of the torso with solid confidence (>=0.55) — e.g. Thumbs cross-body digging/swimming
        # (`thumbs_swim_l`/`r`) — neither arm is occluded behind the back, so cross-midline elbow
        # reach is legitimate and must NEVER freeze the visible front arm.
        both_arms_frontal = (
            out[5][2] < torso_z_ref - 0.06
            and out[9][2] < torso_z_ref - 0.06
            and out[6][2] < torso_z_ref - 0.08
            and out[10][2] < torso_z_ref - 0.08
            and min(conf_l, conf_r) >= 0.55
        )
        # True cross-body elbow theft: an elbow moved closer to the OPPOSITE shoulder than its own shoulder
        if both_arms_frontal:
            el_l_stolen = False
            el_r_stolen = False
        else:
            el_l_stolen = (_d3(out[5], sh_r) < _d3(out[5], sh_l) - 0.04) or (_dxy(out[5], sh_r) < _dxy(out[5], sh_l) - 0.04)
            el_r_stolen = (_d3(out[9], sh_l) < _d3(out[9], sh_r) - 0.04) or (_dxy(out[9], sh_l) < _dxy(out[9], sh_r) - 0.04)
        either_elbow_stolen = el_l_stolen or el_r_stolen
        either_low_conf = min(conf_l, conf_r) < 0.70

        if self._entangled_arm is not None and self._entangled_anchor is not None:
            # Hysteresis unlock: stay anchored until arms cleanly separate in both XY and 3D
            # for 2 consecutive frames so occluded back arms never flicker onto the front arm.
            weak_conf = conf_l if self._entangled_arm == "left" else conf_r
            double_still_collapsed = (el_sep < 0.16 and wr_sep < 0.16) or (el_sep_xy < 0.14 and wr_sep_xy < 0.14)
            parallel_still_fused = (
                wr_sep_xy < 0.14
                and el_sep_xy < 0.18
                and f_dot > 0.70
                and (weak_conf < 0.72 or either_elbow_stolen)
            )
            low_conf_still_glued = (wr_sep < 0.16 or el_sep < 0.16 or wr_sep_xy < 0.14 or el_sep_xy < 0.14) and weak_conf < 0.70
            if (double_still_collapsed or parallel_still_fused or low_conf_still_glued) and not both_arms_frontal:
                self._entangle_unlock_streak = 0
                _apply_anchor(self._entangled_arm)
                return out
            self._entangle_unlock_streak += 1
            if self._entangle_unlock_streak < 2:
                # C1-smooth 50% halfway release on 1st clean frame to prevent 7 m/s unlock teleports
                _apply_anchor(self._entangled_arm, blend=0.50)
                return out
            self._just_unlocked_arm = self._entangled_arm
            self._entangled_arm = None
            self._entangled_anchor = None
            self._entangled_px_anchor = None
            self._entangle_unlock_streak = 0

        # Trigger A: Geometric Double-Overlap in 3D OR camera XY
        # Catches occluded back arms glued onto the visible front arm (even with fooled 0.85+ conf),
        # while NEVER freezing legitimate frontal two-hand chest poses (e.g. Thumbs chorus/open/swim,
        # where elbows are clearly in front of the torso with solid confidence).
        weak_side = None
        if both_arms_frontal:
            if el_sep < 0.09 and wr_sep < 0.09:
                weak_side = _pick_impostor_side()
        elif either_low_conf:
            if (el_sep < 0.20 and wr_sep < 0.18) or (el_sep_xy < 0.16 and wr_sep_xy < 0.16):
                weak_side = _pick_impostor_side()
        else:
            if (
                ((el_sep < 0.14 and wr_sep < 0.14) or (el_sep_xy < 0.12 and wr_sep_xy < 0.12))
                and (either_elbow_stolen or (el_sep < 0.09 and wr_sep < 0.09))
            ):
                weak_side = _pick_impostor_side()

        # Trigger B: Parallel-Forearm Fusion (occluded or stolen arm glued parallel onto visible arm)
        # Requires at least one occlusion/theft cue (low conf, elbow stolen across midline, or behind-torso
        # Z-split where one elbow is behind torso >= 14cm behind the front elbow) so legitimate visible
        # frontal parallel center-to-side sweeps (e.g. Thumbs pull / across / swim) are NEVER frozen.
        behind_torso_z_split = (
            abs(out[5][2] - out[9][2]) >= 0.14
            and max(out[5][2], out[9][2]) > torso_z_ref + 0.04
        )
        if (
            weak_side is None
            and not both_arms_frontal
            and wr_sep_xy < 0.15
            and el_sep_xy < 0.25
            and f_dot > 0.65
            and (either_low_conf or either_elbow_stolen or behind_torso_z_split)
        ):
            weak_side = _pick_impostor_side()

        if weak_side is None and not both_arms_frontal:
            # Trigger C: Low-conf wrist/elbow theft (both 1-frame snap AND gradual multi-frame drift)
            not_symmetric_clap = (el_sep_xy < 0.28 or f_dot > 0.35)
            close_hit = (wr_sep < 0.14 or el_sep < 0.14 or wr_sep_xy < 0.14 or el_sep_xy < 0.14)
            if close_hit and not_symmetric_clap:
                disp_l = _d3(out[6], prev[6])
                disp_r = _d3(out[10], prev[10])
                left_stole = (
                    (conf_l < 0.58 and (conf_r - conf_l) >= 0.14)
                    or (conf_l < 0.65 and disp_l > 0.20 and disp_r < 0.14)
                )
                right_stole = (
                    (conf_r < 0.58 and (conf_l - conf_r) >= 0.14)
                    or (conf_r < 0.65 and disp_r > 0.20 and disp_l < 0.14)
                )
                if left_stole and not right_stole:
                    weak_side = "left"
                elif right_stole and not left_stole:
                    weak_side = "right"

        if weak_side is not None:
            self._entangled_arm = weak_side
            self._entangled_anchor = _make_anchor(weak_side)
            self._entangle_unlock_streak = 0
            _apply_anchor(weak_side)
            return out

        return out

    def _guard_rear_arm_occlusion(self, joints, dt_sec: float):
        """
        Standalone Shoulder-Frame Occlusion Anchor for heavy rear-arm occlusions (e.g., arm held or
        swinging behind the lower back without colliding with the opposite arm):
          - Continuously caches each visible arm's (elbow, wrist, hand) pose & filtered velocity
            in the local orthonormal torso/shoulder frame `(u_right, u_up, u_back)`.
          - Activates ONLY on genuinely occluded arms (`wr_conf < 0.38 & el_conf < 0.52`, OR
            `wr_conf < 0.45` behind the torso silhouette), leaving all visible moves (`wr_conf >= 0.48`)
            100% untouched.
          - Applies short damped entry inertia (~120 ms) with rigid bone-length preservation, torso
            volume exclusion, confidence-proportional C1 blend, and 2-frame clean hysteresis unlock.
        """
        self._just_unlocked_occ_sides = set()
        if len(joints) < 12:
            return joints

        out = list(joints)
        sh_c = out[2]
        inv_dt = 1.0 / max(1e-4, dt_sec)

        def _v3_len(v) -> float:
            return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

        def _v3_sub(a, b):
            return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

        def _v3_add(a, b):
            return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

        def _clamp_speed(v, max_mps: float):
            s = _v3_len(v)
            if s > max_mps and s > 1e-6:
                sc = max_mps / s
                return (v[0] * sc, v[1] * sc, v[2] * sc)
            return v

        def _reproject_chain(el_l, wr_l, hd_l, lens):
            l_up, l_fo, l_ha = lens
            e_dir = self._vec3_norm(el_l)
            if e_dir is not None and l_up >= 0.10:
                el_l = (e_dir[0] * l_up, e_dir[1] * l_up, e_dir[2] * l_up)
            f_dir = self._vec3_norm(_v3_sub(wr_l, el_l))
            if f_dir is not None and l_fo >= 0.10:
                wr_l = (el_l[0] + f_dir[0] * l_fo, el_l[1] + f_dir[1] * l_fo, el_l[2] + f_dir[2] * l_fo)
            h_dir = self._vec3_norm(_v3_sub(hd_l, wr_l))
            if h_dir is not None and l_ha >= 0.04:
                hd_l = (wr_l[0] + h_dir[0] * l_ha, wr_l[1] + h_dir[1] * l_ha, wr_l[2] + h_dir[2] * l_ha)
            return (el_l, wr_l, hd_l)

        for side, sh_i, el_i, wr_i, hd_i in (("left", 4, 5, 6, 7), ("right", 8, 9, 10, 11)):
            if self._entangled_arm == side:
                self._rear_occ_anchor.pop(side, None)
                self._rear_occ_vel_local.pop(side, None)
                self._rear_occ_bone_lens.pop(side, None)
                self._rear_occ_age.pop(side, None)
                self._rear_occ_unlock_streak.pop(side, None)
                continue

            sh, el, wr, _hd = out[sh_i], out[el_i], out[wr_i], out[hd_i]
            el_conf, wr_conf = el[3], wr[3]
            cur_loc = tuple(
                self._world_to_torso((out[j][0] - sh[0], out[j][1] - sh[1], out[j][2] - sh[2]))
                for j in (el_i, wr_i, hd_i)
            )

            if side not in self._rear_occ_anchor:
                # Cache clean local pose & filtered entry velocity while arm is clearly visible
                if wr_conf >= 0.65 and el_conf >= 0.60 and sh[3] >= 0.45:
                    prev_clean = self._last_clean_arm_local.get(side)
                    if prev_clean is not None:
                        prev_v = self._last_clean_arm_vel_local.get(side, ((0.0, 0.0, 0.0),) * 3)
                        new_v = []
                        for k in range(3):
                            raw_v = (
                                (cur_loc[k][0] - prev_clean[k][0]) * inv_dt,
                                (cur_loc[k][1] - prev_clean[k][1]) * inv_dt,
                                (cur_loc[k][2] - prev_clean[k][2]) * inv_dt,
                            )
                            raw_v = _clamp_speed(raw_v, 1.20)
                            new_v.append((
                                prev_v[k][0] * 0.55 + raw_v[0] * 0.45,
                                prev_v[k][1] * 0.55 + raw_v[1] * 0.45,
                                prev_v[k][2] * 0.55 + raw_v[2] * 0.45,
                            ))
                        self._last_clean_arm_vel_local[side] = tuple(new_v)
                    self._last_clean_arm_local[side] = cur_loc
                    continue

                if sh[3] < 0.45 or wr_conf >= 0.48:
                    continue

                wr_spine_loc = self._world_to_torso((wr[0] - sh_c[0], wr[1] - sh_c[1], wr[2] - sh_c[2]))
                prev_clean = self._last_clean_arm_local.get(side)
                prev_lb = prev_clean[1][2] if prev_clean is not None else 0.0

                severe_drop = (wr_conf < 0.38 and el_conf < 0.52)
                behind_torso_drop = (
                    wr_conf < 0.45
                    and (wr_spine_loc[2] > 0.03 or prev_lb > 0.04)
                    and abs(wr_spine_loc[0]) < 0.18
                )
                if not (severe_drop or behind_torso_drop):
                    continue

                if prev_clean is not None:
                    entry_loc = prev_clean
                else:
                    sx = -1.0 if side == "left" else 1.0
                    entry_loc = (
                        (sx * 0.08, -0.26, 0.10),
                        (sx * 0.02, -0.40, 0.16),
                        (-sx * 0.03, -0.44, 0.18),
                    )
                l_up = _v3_len(entry_loc[0])
                l_fo = _v3_len(_v3_sub(entry_loc[1], entry_loc[0]))
                l_ha = _v3_len(_v3_sub(entry_loc[2], entry_loc[1]))
                self._rear_occ_anchor[side] = entry_loc
                self._rear_occ_bone_lens[side] = (l_up, l_fo, l_ha)
                self._rear_occ_vel_local[side] = self._last_clean_arm_vel_local.get(
                    side, ((0.0, 0.0, 0.0),) * 3
                )
                self._rear_occ_age[side] = 0.0
                self._rear_occ_unlock_streak[side] = 0

            # Active rear occlusion: check 2-frame clean hysteresis unlock
            if wr_conf >= 0.55 and el_conf >= 0.50:
                streak = self._rear_occ_unlock_streak.get(side, 0) + 1
                self._rear_occ_unlock_streak[side] = streak
                if streak >= 2:
                    self._rear_occ_anchor.pop(side, None)
                    self._rear_occ_vel_local.pop(side, None)
                    self._rear_occ_bone_lens.pop(side, None)
                    self._rear_occ_age.pop(side, None)
                    self._rear_occ_unlock_streak.pop(side, None)
                    self._just_unlocked_occ_sides.add(side)
                    self._last_clean_arm_local[side] = cur_loc
                    continue
            else:
                self._rear_occ_unlock_streak[side] = 0

            age = self._rear_occ_age.get(side, 0.0) + dt_sec
            self._rear_occ_age[side] = age
            el_l, wr_l, hd_l = self._rear_occ_anchor[side]
            vel_l = self._rear_occ_vel_local.get(side, ((0.0, 0.0, 0.0),) * 3)
            lens = self._rear_occ_bone_lens.get(side, (0.28, 0.25, 0.09))

            # Short damped entry inertia (~120 ms) with strict bone-length preservation
            if age <= 0.18:
                el_l = _v3_add(el_l, (vel_l[0][0] * dt_sec, vel_l[0][1] * dt_sec, vel_l[0][2] * dt_sec))
                wr_l = _v3_add(wr_l, (vel_l[1][0] * dt_sec, vel_l[1][1] * dt_sec, vel_l[1][2] * dt_sec))
                hd_l = _v3_add(hd_l, (vel_l[2][0] * dt_sec, vel_l[2][1] * dt_sec, vel_l[2][2] * dt_sec))
                decay = math.exp(-dt_sec / 0.075)
                self._rear_occ_vel_local[side] = tuple(
                    (v[0] * decay, v[1] * decay, v[2] * decay) for v in vel_l
                )
                el_l, wr_l, hd_l = _reproject_chain(el_l, wr_l, hd_l, lens)

            # Torso volume exclusion: prevent occluded wrist/hand from clipping forward through chest
            sh_from_spine = self._world_to_torso((sh[0] - sh_c[0], sh[1] - sh_c[1], sh[2] - sh_c[2]))
            wr_spine_r = sh_from_spine[0] + wr_l[0]
            if abs(wr_spine_r) < 0.15 and wr_l[2] < 0.08:
                push_b = 0.08 - wr_l[2]
                wr_l = (wr_l[0], wr_l[1], wr_l[2] + push_b)
                hd_l = (hd_l[0], hd_l[1], hd_l[2] + push_b)
                el_l, wr_l, hd_l = _reproject_chain(el_l, wr_l, hd_l, lens)

            self._rear_occ_anchor[side] = (el_l, wr_l, hd_l)

            # Confidence-proportional C1 blend (relaxes gently after 1.8 s so arm never locks forever).
            # On the 1st clean frame (unlock_streak == 1), blend 50% toward the newly visible arm for a
            # C1-smooth transition before full release on the 2nd consecutive clean frame.
            blend_cap = 0.90 if age <= 1.8 else max(0.45, 0.90 - (age - 1.8) * 0.20)
            if self._rear_occ_unlock_streak.get(side, 0) == 1:
                blend = min(blend_cap, 0.50)
            else:
                blend = min(blend_cap, max(0.0, ((0.55 - wr_conf) / 0.30) * 0.90))
            if blend > 0.01:
                for j_id, loc_j in ((el_i, el_l), (wr_i, wr_l), (hd_i, hd_l)):
                    dx, dy, dz = self._torso_to_world(loc_j)
                    anc = (sh[0] + dx, sh[1] + dy, sh[2] + dz, max(out[j_id][3], 0.32))
                    raw_j = out[j_id]
                    bl = lerp(raw_j, anc, blend)
                    out[j_id] = (bl[0], bl[1], bl[2], max(raw_j[3], 0.32))

        return out

    def _guard_arm_crossover_layers(self, joints, dt_sec: float):
        """
        Soft Depth-Layer Z Separation for frontal arm overlaps (< 0.02 ms/frame):
        When two wrists overlap tightly in camera XY (`< 12 cm`) in front of the torso,
        NEVER hijack or tangent-coast XY (which overshoots circular moves like `thumbs_swim`
        and breaks fast claps / hands-together poses). Instead, preserve ONLY a gentle Z-layer
        separation (`>= 6 cm`) when the two arms had distinct pre-overlap depth layers so
        MediaPipe does not collapse both wrists onto the exact same Z plane.
        """
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints
        if self._entangled_arm is not None or self._rear_occ_anchor:
            self._layer_back_side = None
            return joints

        out = list(joints)
        torso_z_ref = out[0][2]
        wr_sep_xy = math.hypot(out[6][0] - out[10][0], out[6][1] - out[10][1])

        if wr_sep_xy >= 0.12:
            self._layer_back_side = None
            self._layer_age = 0.0
            return out

        # Only act when both wrists are clearly in front of the torso
        if out[6][2] >= torso_z_ref - 0.04 or out[10][2] >= torso_z_ref - 0.04:
            self._layer_back_side = None
            return out

        # Require pre-overlap Z-layer distinction (>= 5 cm) so symmetric claps at equal Z stay untouched
        prev_dz = prev[6][2] - prev[10][2]
        if self._layer_back_side is None:
            if abs(prev_dz) < 0.05:
                return out
            self._layer_back_side = "left" if prev_dz > 0.0 else "right"
            self._layer_age = 0.0

        self._layer_age += dt_sec
        if self._layer_age > 0.25:
            self._layer_back_side = None
            return out

        back_side = self._layer_back_side
        b_wr, b_hd = (6, 7) if back_side == "left" else (10, 11)
        f_wr = 10 if back_side == "left" else 6

        # Gentle Z-only separation: keep Back Layer wrist >= 6 cm behind Front Layer wrist (max 5cm nudge/tick).
        # Keep conf >= 0.42 (TRACKED) so Durango's `rejecting inferred joints` filter never drops live X-crosses.
        min_back_z = min(torso_z_ref + 0.02, out[f_wr][2] + 0.06)
        cur_bz = out[b_wr][2]
        nudge_z = min(0.05, (min_back_z - cur_bz) * 0.65) if cur_bz < min_back_z else 0.0
        out[b_wr] = (out[b_wr][0], out[b_wr][1], cur_bz + nudge_z, max(0.42, min(out[b_wr][3], 0.65)))
        out[b_hd] = (out[b_hd][0], out[b_hd][1], out[b_hd][2] + nudge_z, max(0.42, min(out[b_hd][3], 0.65)))

        return out

    def update_base_alpha(self, alpha):
        self.base_alpha = float(alpha)

    @staticmethod
    def _cutoff_alpha(cutoff_hz: float, dt_sec: float) -> float:
        """Exact continuous-time low-pass smoothing factor: 1 - exp(-2 * pi * fc * dt)."""
        return _cal_cutoff_alpha(cutoff_hz, dt_sec)

    @classmethod
    def _dt_adjusted_alpha(cls, alpha_at_ref: float, dt_sec: float) -> float:
        """Converts a 30 Hz EMA factor into the continuous-time equivalent for `dt_sec`."""
        return _cal_dt_adjusted_alpha(alpha_at_ref, dt_sec, cls.REF_DT)

    def _base_min_cutoffs(self) -> tuple[float, float]:
        """Maps user `base_alpha` [0.15..0.95] to resting One-Euro cutoff frequencies (Hz) for XY and Z."""
        a = min(0.95, max(0.15, self.base_alpha))
        # Calibrated around base_alpha=0.55 -> 1.44 Hz XY / 0.89 Hz Z; 0.75 -> 1.69 Hz XY / 1.05 Hz Z
        min_fc_xy = 0.75 + 1.25 * a
        min_fc_z = min_fc_xy * 0.62
        return min_fc_xy, min_fc_z

    def _suppress_unconfirmed_kinematic_spikes(self, joints, dt_sec):
        """Keep one-frame landmark teleports out of the velocity/filter state (with separate Z-flip guard)."""
        self._kinematic_spike_joints = set()
        self._kinematic_spike_z_joints = set()
        prev_probe = self._spike_probe_vel
        self._spike_probe_vel = {}
        if not self.prev_raw_joints or len(self.prev_raw_joints) != len(joints):
            return joints

        prev_vel = self.prev_raw_vel or [(0.0, 0.0, 0.0)] * len(joints)
        unlocked_ids = set()
        if self._just_unlocked_arm == "left" or "left" in self._just_unlocked_occ_sides:
            unlocked_ids.update((5, 6, 7))
        if self._just_unlocked_arm == "right" or "right" in self._just_unlocked_occ_sides:
            unlocked_ids.update((9, 10, 11))
        guarded = list(joints)
        for i, curr in enumerate(joints):
            # Whole-body translations are handled by the existing torso/calibrator
            # path.  Energy spikes are produced by a limb changing independently.
            if i not in self.OCCLUDABLE_LIMB_JOINTS or i in unlocked_ids:
                continue
            prev = self.prev_raw_joints[i]
            dx, dy, dz = curr[0] - prev[0], curr[1] - prev[1], curr[2] - prev[2]
            displacement = math.sqrt(dx * dx + dy * dy + dz * dz)
            speed = displacement / max(1e-6, dt_sec)
            if speed <= 1e-6:
                continue

            pv = prev_vel[i] if i < len(prev_vel) else (0.0, 0.0, 0.0)
            prev_speed = math.sqrt(pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2])
            if prev_speed <= 0.85 and i in prev_probe:
                # Recall the clamped velocity vector from a 1st-frame spike so a genuinely
                # coherent 2nd-frame punch/kick can confirm and unlock CONFIRMED_LIMB_SPEED_MPS.
                pv = prev_probe[i]
                prev_speed = math.sqrt(pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2])

            coherent = False
            if prev_speed > 0.85:
                dot = (dx * pv[0] + dy * pv[1] + dz * pv[2]) / (displacement * prev_speed)
                coherent = dot > 0.55

            limit = self.CONFIRMED_LIMB_SPEED_MPS if coherent else self.UNCONFIRMED_LIMB_SPEED_MPS
            z_coherent = (abs(pv[2]) > 0.85 and (dz * pv[2]) > 0.0)
            limit_z = self.CONFIRMED_LIMB_Z_MPS if (coherent or z_coherent) else self.UNCONFIRMED_LIMB_Z_MPS
            speed_xy = math.hypot(dx, dy) / max(1e-6, dt_sec)
            speed_z = abs(dz) / max(1e-6, dt_sec)
            # Bidirectional Soft/Medium-Move Z Confirmation Gate:
            # When XY hand motion is soft/moderate (< 1.35 m/s), unconfirmed 1-frame monocular Z snaps
            # (both forward -Z and backward +Z, e.g. hand near head/hair/hips in Maneater) would otherwise
            # inject 9..16.7 cm depth jumps and BoneLengthChanges. Cap 1st-frame Z velocity AND absolute
            # single-tick step (<= 5.5 cm even when dt rises) while preserving 2nd-frame confirmed jabs.
            soft_z_step_cap = None
            if i in (5, 6, 7, 9, 10, 11) and speed_xy < 1.35 and not z_coherent:
                if speed_xy < 0.35:
                    light_z_cap = 1.05
                elif speed_xy < 0.85:
                    light_z_cap = 1.35
                else:
                    light_z_cap = 1.55
                limit_z = min(limit_z, light_z_cap)
                soft_z_step_cap = 0.055

            # Stationary-XY monocular Z-flip brake: a limb held nearly still in XY (< 0.50 m/s)
            # cannot physically flip backward PAST the shoulder/torso plane (+Z depth-sign inversion),
            # while genuine frontal jabs & pull-backs in front of the chest stay 100% full-energy.
            if speed_xy < 0.50 and dz > 0.0 and i in (5, 6, 7, 9, 10, 11):
                sh_ref_z = joints[4][2] if i in (5, 6, 7) else joints[8][2]
                if curr[2] > sh_ref_z + 0.03 or (prev[2] < sh_ref_z - 0.15 and curr[2] > prev[2] + 0.14):
                    limit_z = min(limit_z, 1.65)
            elif i in (5, 6, 7, 9, 10, 11) and len(joints) >= 9:
                # Horizontal cross-chest Z-belly guard: during fast lateral X-crosses in front
                # of the torso (dominant horizontal sweep), monocular Z often balloons +/-10-12 cm
                # in 1 frame; cap spurious cross-chest Z bursts without touching frontal jabs.
                vx_abs = abs(dx) / max(1e-6, dt_sec)
                vy_abs = abs(dy) / max(1e-6, dt_sec)
                sh_ref_z = joints[4][2] if i in (5, 6, 7) else joints[8][2]
                if vx_abs >= 1.60 and vx_abs > 1.35 * vy_abs and speed_z > 1.85:
                    sh_l_x, sh_r_x = joints[4][0], joints[8][0]
                    x_lo = min(sh_l_x, sh_r_x) - 0.25
                    x_hi = max(sh_l_x, sh_r_x) + 0.25
                    if x_lo <= curr[0] <= x_hi and curr[2] < sh_ref_z - 0.04:
                        limit_z = min(limit_z, 1.85)
                elif dy > 0.0 and vy_abs >= 1.50 and vy_abs > 1.35 * vx_abs and dz < 0.0 and speed_z > 1.65:
                    # Vertical upward-throw Z-balloon guard (e.g. floor-pickup to overhead Gold Moves):
                    # stops monocular Z from pushing raised hands -45..-50 cm forward while rising.
                    if curr[2] < sh_ref_z - 0.28:
                        limit_z = min(limit_z, 1.65)

            clamped_dx, clamped_dy, clamped_dz = dx, dy, dz
            clamped_z = False
            clamped_xy = False
            if speed_z > limit_z and abs(dz) > 1e-6:
                clamped_dz = math.copysign(limit_z * dt_sec, dz)
                clamped_z = True
            if soft_z_step_cap is not None and abs(clamped_dz) > soft_z_step_cap:
                clamped_dz = math.copysign(soft_z_step_cap, clamped_dz)
                clamped_z = True

            eff_disp = math.sqrt(clamped_dx * clamped_dx + clamped_dy * clamped_dy + clamped_dz * clamped_dz)
            eff_speed = eff_disp / max(1e-6, dt_sec)
            if eff_speed > limit and eff_disp > 1e-6:
                scale = (limit * dt_sec) / eff_disp
                clamped_dx *= scale
                clamped_dy *= scale
                clamped_dz *= scale
                clamped_xy = True

            if clamped_xy or clamped_z:
                if clamped_xy:
                    self._kinematic_spike_joints.add(i)
                if clamped_z:
                    self._kinematic_spike_z_joints.add(i)
                inv_dt_safe = 1.0 / max(1e-6, dt_sec)
                self._spike_probe_vel[i] = (
                    clamped_dx * inv_dt_safe,
                    clamped_dy * inv_dt_safe,
                    clamped_dz * inv_dt_safe,
                )
                guarded[i] = (
                    prev[0] + clamped_dx,
                    prev[1] + clamped_dy,
                    prev[2] + clamped_dz,
                    min(curr[3], 0.55) if clamped_xy else curr[3],
                )
        return guarded

    def apply(
        self,
        joints,
        dt=None,
        learned_hand_length=None,
        learned_foot_length=None,
        learned_forearm_length=None,
        a_pose_locked: bool = False,
        measured_latency_ms: Optional[float] = None,
    ):
        now = time.perf_counter()
        if self.prev_joints is None or len(self.prev_joints) != len(joints):
            init_joints = [tuple(j) for j in joints]
            saved = self._reacquire_from_joints
            saved_ts = self._reacquire_saved_ts
            self._reacquire_from_joints = None
            self._reacquire_saved_ts = None
            if (
                saved is not None
                and saved_ts is not None
                and len(saved) == len(init_joints)
                and (now - saved_ts) <= 2.0
            ):
                max_jump = 0.0
                for j_idx in EXTREMITY_JOINTS:
                    if j_idx < len(init_joints):
                        dj = math.sqrt(
                            (init_joints[j_idx][0] - saved[j_idx][0]) ** 2
                            + (init_joints[j_idx][1] - saved[j_idx][1]) ** 2
                            + (init_joints[j_idx][2] - saved[j_idx][2]) ** 2
                        )
                        if dj > max_jump:
                            max_jump = dj
                if max_jump > 0.12:
                    init_joints = [
                        (
                            saved[k][0] + 0.35 * (init_joints[k][0] - saved[k][0]),
                            saved[k][1] + 0.35 * (init_joints[k][1] - saved[k][1]),
                            saved[k][2] + 0.35 * (init_joints[k][2] - saved[k][2]),
                            init_joints[k][3],
                        )
                        for k in range(len(init_joints))
                    ]
                    self._reacquire_blend_rem = self._reacquire_blend_total
            self.prev_joints = init_joints
            self.prev_raw_joints = [tuple(j) for j in joints]
            self.prev_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.prev_raw_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.prev_raw_acc_xy = [(0.0, 0.0) for _ in joints]
            self.prev_out_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.trend_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self._prev_lead = [(0.0, 0.0, 0.0) for _ in joints]
            self._dt_ema = None
            self._last_effective_lead_sec = 0.0
            self._last_universal_lead_sec = 0.0
            self.last_time = now
            self._update_spin_state(joints, self.REF_DT)
            self._update_torso_frame(joints, self.REF_DT)
            # Seed clean arm-offset cache on initial frame in local torso/shoulder frame
            if len(joints) >= 12:
                el_xy0 = math.hypot(joints[5][0] - joints[9][0], joints[5][1] - joints[9][1])
                wr_xy0 = math.hypot(joints[6][0] - joints[10][0], joints[6][1] - joints[10][1])
                for side, sh_i, ids in (("left", 4, (5, 6, 7)), ("right", 8, (9, 10, 11))):
                    sh_p = joints[sh_i]
                    if min(joints[ids[0]][3], joints[ids[1]][3]) >= 0.65:
                        loc0 = tuple(
                            self._world_to_torso(
                                (joints[j_id][0] - sh_p[0], joints[j_id][1] - sh_p[1], joints[j_id][2] - sh_p[2])
                            )
                            for j_id in ids
                        )
                        self._last_clean_arm_local[side] = loc0
                        if el_xy0 >= 0.24 and wr_xy0 >= 0.20 and min(joints[ids[0]][3], joints[ids[1]][3]) >= 0.70:
                            self._last_clean_arm_offsets[side] = loc0
            return self.prev_joints

        if dt is None:
            if self.last_time is not None:
                raw_dt = now - self.last_time
                if raw_dt >= 0.15:
                    self._reacquire_blend_rem = max(self._reacquire_blend_rem, self._reacquire_blend_total)
                # If called in a tight synthetic burst (< 2ms), treat as reference tick
                dt_sec = self.REF_DT if raw_dt < 0.002 else min(0.10, max(0.004, raw_dt))
            else:
                dt_sec = self.REF_DT
        else:
            raw_explicit = float(dt)
            wall_gap = (now - self.last_time) if self.last_time is not None else 0.0
            if self.last_time is not None and max(raw_explicit, wall_gap) >= 0.15:
                self._reacquire_blend_rem = max(self._reacquire_blend_rem, self._reacquire_blend_total)
            dt_sec = min(0.10, max(0.004, raw_explicit))
        self.last_time = now

        # Track 360-degree spin phase & orthonormal torso/shoulder frame BEFORE arm guards
        is_side_profile, spin_active = self._update_spin_state(joints, dt_sec)
        self._update_torso_frame(joints, dt_sec)

        # Guard against MediaPipe Left<->Right arm swaps, hidden-arm theft, rear-arm occlusions,
        # and frontal depth-layered arm crossovers (e.g. Thumbs digging/swimming)
        joints = self._guard_arm_entanglement(joints, spin_active=spin_active)
        joints = self._guard_rear_arm_occlusion(joints, dt_sec)
        joints = self._guard_arm_crossover_layers(joints, dt_sec)
        joints = self._suppress_unconfirmed_kinematic_spikes(joints, dt_sec)

        inv_dt = 1.0 / dt_sec
        # Derivative low-pass factors (continuous-time exact)
        a_d_xy = self._cutoff_alpha(self.D_CUTOFF_XY, dt_sec)
        a_d_z = self._cutoff_alpha(self.D_CUTOFF_Z, dt_sec)
        min_fc_xy, min_fc_z = self._base_min_cutoffs()
        # Firmer resting cutoff on extremities (wrists/hands/feet), slightly crisper Z on ankles/feet for scissor kicks
        ext_min_fc_xy = min(min_fc_xy, 1.35)
        ext_min_fc_z = min(min_fc_z, 0.65)
        foot_min_fc_z = min(min_fc_z, 0.82)

        # dt-scaled physical teleport guard (~10.5 m/s at 30 FPS = 0.35m/frame)
        glitch_disp = max(0.32, 0.35 * (dt_sec / self.REF_DT))
        max_alpha_xy = min(0.95, max(self.alpha_fast, 0.50))
        max_alpha_ext_xy = min(0.92, self.alpha_fast)
        max_alpha_ext_z = min(0.88, self.alpha_fast - 0.04)

        # Measure torso (HipCenter) displacement to distinguish genuine whole-body motion
        # from physically impossible 1-frame MediaPipe limb-swap teleport spikes.
        hip_disp = 0.0
        if len(joints) > 0 and len(self.prev_joints) > 0:
            h0, h1 = self.prev_joints[0], joints[0]
            hip_disp = math.sqrt((h1[0] - h0[0]) ** 2 + (h1[1] - h0[1]) ** 2 + (h1[2] - h0[2]) ** 2)

        prev_raw_list = self.prev_raw_joints if (self.prev_raw_joints and len(self.prev_raw_joints) == len(joints)) else self.prev_joints
        prev_vel_list = self.prev_vel if (self.prev_vel and len(self.prev_vel) == len(joints)) else [(0.0, 0.0, 0.0)] * len(joints)
        prev_rvel_list = self.prev_raw_vel if (self.prev_raw_vel and len(self.prev_raw_vel) == len(joints)) else [(0.0, 0.0, 0.0)] * len(joints)
        prev_racc_list = self.prev_raw_acc_xy if (self.prev_raw_acc_xy and len(self.prev_raw_acc_xy) == len(joints)) else [(0.0, 0.0)] * len(joints)
        prev_ovel_list = self.prev_out_vel if (self.prev_out_vel and len(self.prev_out_vel) == len(joints)) else [(0.0, 0.0, 0.0)] * len(joints)
        trend_vel_list = self.trend_vel if (self.trend_vel and len(self.trend_vel) == len(joints)) else [(0.0, 0.0, 0.0)] * len(joints)
        prev_lead_list = self._prev_lead if (self._prev_lead and len(self._prev_lead) == len(joints)) else [(0.0, 0.0, 0.0)] * len(joints)

        # Live inference cadence EMA: feedforward Velocity-Lead is ONLY active when real inference
        # sustains high FPS (>= 48 FPS -> 100%, tapering smoothly to 0ms at <= 38 FPS) so 28-32 FPS
        # laptops never suffer +/-15-38g feedforward sawtooth reversals.
        if self._dt_ema is None:
            self._dt_ema = dt_sec
        else:
            self._dt_ema = 0.88 * self._dt_ema + 0.12 * dt_sec
        fps_scale = max(
            0.0,
            min(
                1.0,
                (self.LEAD_ZERO_FPS_DT - self._dt_ema) / max(1e-6, self.LEAD_ZERO_FPS_DT - self.LEAD_FULL_FPS_DT),
            ),
        )
        if self.latency_lead_sec > 1e-4:
            lead_sec = self.latency_lead_sec * fps_scale
        else:
            lead_sec = 0.0
        univ_lead_sec = 0.0
        if measured_latency_ms is not None and measured_latency_ms > 2.0:
            meas_s = max(0.0, min(0.050, float(measured_latency_ms) / 1000.0))
            if fps_scale > 0.0 and self.latency_lead_sec > 1e-4:
                lead_sec = min(0.022, max(lead_sec, 0.70 * meas_s * fps_scale), 0.45 * dt_sec)
            elif lead_sec < 1e-4:
                # Universal conservative 30 FPS phase-lead (jerk- & coherence-gated, XY-only, <= 8 ms)
                univ_lead_sec = min(0.008, 0.35 * meas_s, 0.24 * dt_sec)
        self._last_effective_lead_sec = lead_sec
        self._last_universal_lead_sec = univ_lead_sec

        torso_z = joints[0][2] if len(joints) >= 20 else 2.0

        # Precompute elbow & knee raw XY velocities for anatomical coherence check in Jerk Sharp-Attack,
        # and child wrist/ankle raw XY speeds for parent-child kinematic coupling (prevents elbow/knee lag
        # from stretching forearms/calves during circular wheels, rapid flexes & skiing kicks).
        elbow_vel_xy = {}
        child_vel_xy = {}
        if len(joints) >= 19 and len(prev_raw_list) >= 19:
            for p_idx, c_idx in ((5, 6), (9, 10), (13, 14), (17, 18)):
                evx = (joints[p_idx][0] - prev_raw_list[p_idx][0]) * inv_dt
                evy = (joints[p_idx][1] - prev_raw_list[p_idx][1]) * inv_dt
                elbow_vel_xy[p_idx] = (evx, evy, math.hypot(evx, evy), joints[p_idx][3])
                cvx = (joints[c_idx][0] - prev_raw_list[c_idx][0]) * inv_dt
                cvy = (joints[c_idx][1] - prev_raw_list[c_idx][1]) * inv_dt
                child_vel_xy[p_idx] = (math.hypot(cvx, cvy), joints[c_idx][3])
        elif len(joints) >= 12 and len(prev_raw_list) >= 12:
            for p_idx, c_idx in ((5, 6), (9, 10)):
                evx = (joints[p_idx][0] - prev_raw_list[p_idx][0]) * inv_dt
                evy = (joints[p_idx][1] - prev_raw_list[p_idx][1]) * inv_dt
                elbow_vel_xy[p_idx] = (evx, evy, math.hypot(evx, evy), joints[p_idx][3])
                cvx = (joints[c_idx][0] - prev_raw_list[c_idx][0]) * inv_dt
                cvy = (joints[c_idx][1] - prev_raw_list[c_idx][1]) * inv_dt
                child_vel_xy[p_idx] = (math.hypot(cvx, cvy), joints[c_idx][3])

        smoothed = []
        output_joints = []
        next_vel = []
        next_raw_vel = []
        next_raw_acc_xy = []
        next_out_vel = []
        next_trend = []
        next_lead = []
        for i, (curr, prev, prev_raw, pvel, prvel, pracc, povel, tvel, plead) in enumerate(zip(joints, self.prev_joints, prev_raw_list, prev_vel_list, prev_rvel_list, prev_racc_list, prev_ovel_list, trend_vel_list, prev_lead_list, strict=False)):
            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]
            dz = curr[2] - prev[2]
            disp = math.sqrt(dx * dx + dy * dy + dz * dz)

            # Raw input velocity (cancels alternating jitter to ~0 in the derivative LPF while
            # responding immediately on the first tick of a smooth slow ramp!)
            rvx = (curr[0] - prev_raw[0]) * inv_dt
            rvy = (curr[1] - prev_raw[1]) * inv_dt
            rvz = (curr[2] - prev_raw[2]) * inv_dt
            rax_xy = (rvx - prvel[0]) * inv_dt
            ray_xy = (rvy - prvel[1]) * inv_dt

            unlocked_arm_ids = (
                (5, 6, 7) if self._just_unlocked_arm == "left"
                else ((9, 10, 11) if self._just_unlocked_arm == "right" else ())
            )
            is_glitch = (
                (i not in unlocked_arm_ids)
                and (
                    (i in EXTREMITY_JOINTS and disp > glitch_disp and hip_disp < 0.12)
                    or i in self._kinematic_spike_joints
                )
            )
            # If HandLeft(7)/HandRight(11) moves coherently with its own Wrist(6/10) during a fast arm swing
            # (within anatomical hand length <= 0.18m of the new wrist), do NOT stall the hand behind the wrist!
            if is_glitch and i in (7, 11):
                wi = i - 1
                cw = joints[wi]
                pw = self.prev_joints[wi]
                hw_curr = math.sqrt((curr[0] - cw[0]) ** 2 + (curr[1] - cw[1]) ** 2 + (curr[2] - cw[2]) ** 2)
                w_disp = math.sqrt((cw[0] - pw[0]) ** 2 + (cw[1] - pw[1]) ** 2 + (cw[2] - pw[2]) ** 2)
                if hw_curr <= 0.18 and w_disp <= glitch_disp and w_disp >= 0.15:
                    is_glitch = False

            # Occlusion / 360-spin guard: far-side limb behind torso during a turn or severe blind jump
            # coasts softly and reports conf <= 0.30 -> Kinect NUI_SKELETON_POSITION_INFERRED (no fake X!).
            is_occluded = False
            if i in self.OCCLUDABLE_LIMB_JOINTS:
                behind_torso_spin = (is_side_profile or spin_active) and (curr[2] > torso_z + 0.08) and (curr[3] < 0.58)
                low_vis_jump = (curr[3] < 0.22) and (disp > 0.22)
                if behind_torso_spin or low_vis_jump:
                    is_occluded = True

            lx = ly = lz = 0.0
            target_lx = target_ly = target_lz = 0.0
            new_conf = curr[3]

            if is_glitch or is_occluded:
                # Do not let a 1-frame teleport spike or occluded spin hallucination poison velocity/trend
                vx_hat, vy_hat, vz_hat = pvel[0] * 0.6, pvel[1] * 0.6, pvel[2] * 0.6
                tvx, tvy, tvz = tvel[0] * 0.5, tvel[1] * 0.5, tvel[2] * 0.5
                eff_alpha_xy = self._dt_adjusted_alpha(0.20 if is_occluded else 0.22, dt_sec)
                eff_alpha_z = self._dt_adjusted_alpha(0.16 if is_occluded else 0.18, dt_sec)
                new_x = prev[0] + eff_alpha_xy * dx
                new_y = prev[1] + eff_alpha_xy * dy
                new_z = prev[2] + eff_alpha_z * dz
                if is_occluded:
                    new_conf = min(curr[3], 0.30)
            else:
                vx_hat = pvel[0] + a_d_xy * (rvx - pvel[0])
                vy_hat = pvel[1] + a_d_xy * (rvy - pvel[1])
                vz_hat = pvel[2] + a_d_z * (rvz - pvel[2])

                speed_hat_xy = math.hypot(vx_hat, vy_hat)
                speed_hat_z = abs(vz_hat)
                raw_speed_xy = math.hypot(rvx, rvy)
                raw_speed_z = abs(rvz)

                # 2-frame coherent rhythmic velocity gated strictly to genuine fast beats (> 0.85 m/s):
                # keeps slow & medium precision moves (0.15-0.85 m/s, e.g. No Control / 365 / Last Friday Night)
                # at pure 2nd-order Holt-One-Euro force smoothness (|dv|/v ~0.25) while preserving fast punches.
                coh_speed_xy = 0.0
                xy_dir_coherent = False
                prev_rs_xy = math.hypot(prvel[0], prvel[1])
                if raw_speed_xy > 0.65 and prev_rs_xy > 0.65:
                    dot_rv = (rvx * prvel[0] + rvy * prvel[1]) / (raw_speed_xy * prev_rs_xy)
                    if dot_rv > 0.50:
                        xy_dir_coherent = True
                        if raw_speed_xy > 0.85 and prev_rs_xy > 0.85:
                            coh_speed_xy = max(0.0, min(raw_speed_xy, prev_rs_xy) - 0.45) * min(1.0, (dot_rv - 0.50) / 0.35)

                coh_speed_z = 0.0
                z_dir_coherent = (raw_speed_z > 0.85 and abs(prvel[2]) > 0.85 and (rvz * prvel[2]) > 0.0)
                if raw_speed_z > 0.90 and abs(prvel[2]) > 0.90 and (rvz * prvel[2]) > 0.0:
                    coh_speed_z = max(0.0, min(raw_speed_z, abs(prvel[2])) - 0.45)

                eff_v_xy = max(0.0, max(speed_hat_xy, coh_speed_xy * 0.85) - self.VEL_DEADZONE_XY)
                eff_v_z = max(0.0, max(speed_hat_z, coh_speed_z * 0.85) - self.VEL_DEADZONE_Z)

                # Parent-child kinematic coupling: when a Wrist/Ankle is in a fast coherent swing,
                # open its parent Elbow/Knee cutoff smoothly so forearms/calves never stretch out of phase.
                c_info = child_vel_xy.get(i)
                if c_info is not None and c_info[1] >= 0.55 and c_info[0] >= 1.25:
                    eff_v_xy = max(eff_v_xy, (c_info[0] - 0.85) * 0.80)

                # Instantaneous fast-attack boost:
                # - On XY: opens early (1.40 m/s) for 2-frame coherent rhythmic punches/kicks, or above 2.45 m/s
                #   for genuine fast swings (e.g. 6.0 m/s whip), while blocking 1-frame light-move twitches.
                # - On Z: STRICTLY gated by 2-frame Z directional coherence so 1-frame monocular depth flips
                #   never open alpha_z or spike Legacy Lab's CurrentEnergyFactor!
                if i in self.HAND_WRIST_JOINTS:
                    atk_xy = self.HAND_PERCUSSIVE_XY_MPS if xy_dir_coherent else self.HAND_PERCUSSIVE_XY_UNCONF_MPS
                    atk_z = self.HAND_PERCUSSIVE_Z_MPS
                    slope_xy, slope_z = 3.4, 3.2
                elif i in self.ANKLE_FOOT_JOINTS:
                    atk_xy = self.FOOT_PERCUSSIVE_XY_MPS if xy_dir_coherent else self.HAND_PERCUSSIVE_XY_UNCONF_MPS
                    atk_z = self.FOOT_PERCUSSIVE_Z_MPS
                    slope_xy, slope_z = 3.2, 3.2
                elif i in (5, 9, 13, 17):
                    atk_xy = 1.65 if xy_dir_coherent else self.FAST_ATTACK_MPS
                    atk_z = 1.45
                    slope_xy, slope_z = 3.2, 2.4
                else:
                    atk_xy, atk_z = self.FAST_ATTACK_MPS, 1.75
                    slope_xy, slope_z = 3.2, 2.2
                fast_boost_xy = max(0.0, raw_speed_xy - atk_xy) * slope_xy
                fast_boost_z = (max(0.0, raw_speed_z - atk_z) * slope_z) if z_dir_coherent else 0.0

                # Anatomical Jerk Sharp-Attack Boost (XY only — never touches monocular Z!):
                # Opens alpha on the 1st frame of an intentional staccato snap/clap or snappy cha-cha/kick
                # leaving TRUE rest (prev_rs_xy < 0.25 m/s) ONLY when jerk >= 450 m/s^3, high confidence
                # (>= 0.65), and parent joint (elbow/knee) moves coherently.
                sharp_attack_xy = False
                if (
                    (i in self.HAND_WRIST_JOINTS or i in self.ANKLE_FOOT_JOINTS)
                    and not xy_dir_coherent
                    and prev_rs_xy < 0.25
                    and raw_speed_xy >= self.JERK_ATTACK_MIN_SPEED_XY
                    and curr[3] >= self.JERK_ATTACK_MIN_CONF
                ):
                    jerk_xy = math.hypot(rax_xy - pracc[0], ray_xy - pracc[1]) * inv_dt
                    if jerk_xy >= self.JERK_ATTACK_XY_MPS3:
                        if i in (6, 7):
                            p_idx = 5
                        elif i in (10, 11):
                            p_idx = 9
                        elif i in (14, 15):
                            p_idx = 13
                        else:
                            p_idx = 17
                        ev_info = elbow_vel_xy.get(p_idx)
                        parent_coherent = False
                        if ev_info is not None and ev_info[3] >= 0.50 and ev_info[2] >= 0.28:
                            edot = (rvx * ev_info[0] + rvy * ev_info[1]) / (raw_speed_xy * ev_info[2])
                            parent_coherent = edot > 0.30
                        if parent_coherent or (raw_speed_xy >= 2.00 and curr[3] >= 0.80):
                            sharp_attack_xy = True
                            fast_boost_xy += min(8.0, (jerk_xy - self.JERK_ATTACK_XY_MPS3) * 0.015)

                fc_base_xy = ext_min_fc_xy if i in EXTREMITY_JOINTS else min_fc_xy
                if i in self.ANKLE_FOOT_JOINTS:
                    fc_base_z = foot_min_fc_z
                elif i in EXTREMITY_JOINTS:
                    fc_base_z = ext_min_fc_z
                else:
                    fc_base_z = min_fc_z

                fc_xy = fc_base_xy + self.BETA_XY * eff_v_xy + fast_boost_xy
                fc_z = fc_base_z + self.BETA_Z * eff_v_z + fast_boost_z

                # C1-continuous Kinect stillness jitter blend: strongly damps micro-tremors (<15mm XY / <20mm Z)
                # at true rest (down to ~0.30 Hz for frozen held poses like 7 Rings) while transitioning smoothly
                # (zero stick-slip cliff!) into slow continuous moves (0.15-0.85 m/s).
                if i in EXTREMITY_JOINTS:
                    d_xy_cur = math.hypot(dx, dy)
                    if d_xy_cur < self.JITTER_RADIUS_XY and speed_hat_xy < 0.18 and raw_speed_xy < 0.45:
                        w_s = min(1.0, (0.18 - speed_hat_xy) / 0.12)
                        w_r = min(1.0, (0.45 - raw_speed_xy) / 0.25)
                        w_d = 1.0 - (d_xy_cur / self.JITTER_RADIUS_XY)
                        fc_xy *= 1.0 - 0.78 * (w_s * w_r * w_d)
                    d_z_cur = abs(dz)
                    if d_z_cur < self.JITTER_RADIUS_Z and speed_hat_z < 0.20 and raw_speed_z < 0.50:
                        w_sz = min(1.0, (0.20 - speed_hat_z) / 0.12)
                        w_rz = min(1.0, (0.50 - raw_speed_z) / 0.25)
                        w_dz = 1.0 - (d_z_cur / self.JITTER_RADIUS_Z)
                        fc_z *= 1.0 - 0.78 * (w_sz * w_rz * w_dz)

                cap_xy = max_alpha_ext_xy if i in EXTREMITY_JOINTS else max_alpha_xy
                cap_z = max_alpha_ext_z if i in EXTREMITY_JOINTS else max_alpha_xy

                eff_alpha_xy = min(cap_xy, self._cutoff_alpha(fc_xy, dt_sec))
                if i in self._kinematic_spike_z_joints:
                    # 1-frame monocular Z depth flip caught: damp Z firmly without stalling XY!
                    eff_alpha_z = self._dt_adjusted_alpha(0.18, dt_sec)
                    vz_hat = pvel[2] * 0.6
                else:
                    eff_alpha_z = min(cap_z, self._cutoff_alpha(fc_z, dt_sec))

                # 2nd-order Holt velocity-trend prediction with dt-invariant fc taper & reversal guard:
                # eliminates slow-ramp phase lag (~12-15ms) without overshoot on sharp corners or punch stops.
                taper_xy = max(0.0, min(1.0, (10.0 - fc_xy) / 7.0))
                taper_z = 0.0 if (i in self._kinematic_spike_z_joints) else max(0.0, min(1.0, (7.0 - fc_z) / 5.0))

                tv_xy_mag = math.hypot(tvel[0], tvel[1])
                if tv_xy_mag > 0.08:
                    d_xy_mag = math.hypot(dx, dy)
                    dot_xy = (dx * tvel[0] + dy * tvel[1]) / (max(1e-6, d_xy_mag) * tv_xy_mag)
                    if dot_xy < 0.25:
                        taper_xy *= max(0.0, (dot_xy + 0.15) / 0.40)
                if abs(tvel[2]) > 0.08 and (dz * tvel[2]) <= 0.0:
                    taper_z = 0.0

                g_xy = self.TREND_GAIN_XY * taper_xy
                g_z = self.TREND_GAIN_Z * taper_z

                pred_x = prev[0] + tvel[0] * dt_sec * g_xy
                pred_y = prev[1] + tvel[1] * dt_sec * g_xy
                pred_z = prev[2] + tvel[2] * dt_sec * g_z

                new_x = pred_x + eff_alpha_xy * (curr[0] - pred_x)
                new_y = pred_y + eff_alpha_xy * (curr[1] - pred_y)
                new_z = pred_z + eff_alpha_z * (curr[2] - pred_z)

                # Physical output acceleration limiter for limbs (Kinect-grade force stability):
                # - Z: caps unconfirmed 1-frame monocular depth snaps at ~3.4g (and sustained Z at ~6.8g),
                #   stopping Legacy Lab's CurrentEnergyFactor from hitting red MALUS on light moves.
                # - XY: caps unconfirmed light/medium twitches (<3.5 m/s) at ~5.7g while leaving genuine
                #   fast swings (>=3.5 m/s) and coherent rhythmic punches completely untouched.
                inst_vx = (new_x - prev[0]) * inv_dt
                inst_vy = (new_y - prev[1]) * inv_dt
                inst_vz = (new_z - prev[2]) * inv_dt
                if i in self.OCCLUDABLE_LIMB_JOINTS:
                    # Anti-whiplash catch-up velocity guard: when alpha opens after damped lag,
                    # never let output speed overshoot the real observed hand speed just to clear backlog.
                    inst_vxy = math.hypot(inst_vx, inst_vy)
                    max_catchup_xy = max(raw_speed_xy, math.hypot(povel[0], povel[1])) * 1.12
                    if inst_vxy > max_catchup_xy and inst_vxy > 0.50:
                        sc_w = max_catchup_xy / inst_vxy
                        inst_vx *= sc_w
                        inst_vy *= sc_w
                        new_x = prev[0] + inst_vx * dt_sec
                        new_y = prev[1] + inst_vy * dt_sec

                    max_catchup_z = max(raw_speed_z, abs(povel[2])) * 1.10
                    if abs(inst_vz) > max_catchup_z and abs(inst_vz) > 0.50:
                        inst_vz = math.copysign(max_catchup_z, inst_vz)
                        new_z = prev[2] + inst_vz * dt_sec

                    # Physical XY output acceleration ceiling:
                    # - Soft/gentle moves (<1.45 m/s) stay calm at ~2.4g (24 m/s^2) so Legacy Lab's
                    #   CurrentEnergyFactor stays smooth instead of spiking to 4-10g on slow gestures.
                    # - Unconfirmed medium twitches (<3.5 m/s) stay clamped at ~5.7g (56 m/s^2).
                    # - Active braking/stops and coherent fast swings respect the full ~17.8g ceiling.
                    prev_out_vxy = math.hypot(povel[0], povel[1])
                    is_braking_xy = (inst_vxy < prev_out_vxy * 0.95) or (raw_speed_xy < 0.35 and inst_vxy <= prev_out_vxy)
                    if (not sharp_attack_xy) and (not is_braking_xy) and raw_speed_xy < 1.45 and prev_out_vxy < 1.65:
                        max_ax_xy = 28.0
                    elif (not xy_dir_coherent) and (not sharp_attack_xy) and (not is_braking_xy) and raw_speed_xy < 3.5:
                        max_ax_xy = self.MAX_OUT_ACCEL_XY_UNCONF_MPS2
                    else:
                        max_ax_xy = self.MAX_OUT_ACCEL_XY_COH_MPS2
                    max_dv_xy = max_ax_xy * dt_sec
                    dvx_o = inst_vx - povel[0]
                    dvy_o = inst_vy - povel[1]
                    dv_xy_mag = math.hypot(dvx_o, dvy_o)
                    if dv_xy_mag > max_dv_xy and dv_xy_mag > 1e-6:
                        sc_a = max_dv_xy / dv_xy_mag
                        inst_vx = povel[0] + dvx_o * sc_a
                        inst_vy = povel[1] + dvy_o * sc_a
                        new_x = prev[0] + inst_vx * dt_sec
                        new_y = prev[1] + inst_vy * dt_sec

                    is_braking_z = abs(inst_vz) < abs(povel[2]) * 0.95
                    if (not z_dir_coherent) and (not is_braking_z) and raw_speed_xy < 1.45 and raw_speed_z < 1.60:
                        max_ax_z = 16.0
                    elif z_dir_coherent or is_braking_z:
                        max_ax_z = self.MAX_OUT_ACCEL_Z_COH_MPS2
                    else:
                        max_ax_z = self.MAX_OUT_ACCEL_Z_UNCONF_MPS2
                    max_dv_z = max_ax_z * dt_sec
                    dvz_o = inst_vz - povel[2]
                    if abs(dvz_o) > max_dv_z:
                        inst_vz = povel[2] + math.copysign(max_dv_z, dvz_o)
                        new_z = prev[2] + inst_vz * dt_sec

                # Critically damped Holt trend update
                a_t_xy = min(0.84, self._cutoff_alpha(1.8 + 2.4 * eff_v_xy + fast_boost_xy, dt_sec))
                a_t_z = min(0.75, self._cutoff_alpha(1.0 + 1.4 * eff_v_z + fast_boost_z, dt_sec))
                tvx = tvel[0] + a_t_xy * (inst_vx - tvel[0])
                tvy = tvel[1] + a_t_xy * (inst_vy - tvel[1])
                tvz = (tvel[2] * 0.5) if (i in self._kinematic_spike_z_joints) else (tvel[2] + a_t_z * (inst_vz - tvel[2]))

                # Feedforward Zero-Lag Kinematic Lead (high-FPS gated & slew-smoothed outside feedback state):
                # neutralizes USB camera + MediaPipe latency delta vs hardware Kinect v1 during coherent
                # high-FPS motion (>= 48 FPS), with slew-rate smoothing so ON/OFF transitions never inject sawtooth spikes.
                target_lx = target_ly = target_lz = 0.0
                if lead_sec > 1e-4 and new_conf >= 0.40:
                    tv_new_xy = math.hypot(tvx, tvy)
                    inst_xy = math.hypot(inst_vx, inst_vy)
                    if tv_new_xy > self.LEAD_MIN_SPEED_XY and tv_xy_mag > 0.12 and inst_xy > 0.12:
                        coh_xy = (inst_vx * tvel[0] + inst_vy * tvel[1]) / (inst_xy * tv_xy_mag)
                        if coh_xy > 0.45:
                            ramp_xy = min(1.0, (tv_new_xy - self.LEAD_MIN_SPEED_XY) / 0.50) * min(1.0, (coh_xy - 0.45) / 0.55)
                            target_lx = tvx * lead_sec * ramp_xy
                            target_ly = tvy * lead_sec * ramp_xy
                            l_mag = math.hypot(target_lx, target_ly)
                            if l_mag > self.LEAD_MAX_DISP_XY:
                                sc_l = self.LEAD_MAX_DISP_XY / l_mag
                                target_lx *= sc_l
                                target_ly *= sc_l
                    if abs(tvz) > self.LEAD_MIN_SPEED_Z and abs(tvel[2]) > 0.12 and (inst_vz * tvel[2]) > 0.0:
                        ramp_z = min(1.0, (abs(tvz) - self.LEAD_MIN_SPEED_Z) / 0.55)
                        target_lz = max(-self.LEAD_MAX_DISP_Z, min(self.LEAD_MAX_DISP_Z, tvz * lead_sec * 0.75 * ramp_z))
                elif univ_lead_sec > 1e-4 and new_conf >= 0.45:
                    # Universal capture_ts phase-lead for 30 FPS webcams/phones:
                    # jerk-gated & strictly coherent XY-only (zero overshoot on stops/reversals, zero Z amplification)
                    tv_new_xy = math.hypot(tvx, tvy)
                    inst_xy = math.hypot(inst_vx, inst_vy)
                    jerk_xy_u = math.hypot((rax_xy - pracc[0]) * inv_dt, (ray_xy - pracc[1]) * inv_dt)
                    if tv_new_xy > 0.28 and tv_xy_mag > 0.16 and inst_xy > 0.16 and jerk_xy_u < 260.0:
                        coh_xy = (inst_vx * tvel[0] + inst_vy * tvel[1]) / (inst_xy * tv_xy_mag)
                        if coh_xy > 0.55:
                            ramp_xy = min(1.0, (tv_new_xy - 0.28) / 0.55) * min(1.0, (coh_xy - 0.55) / 0.45)
                            target_lx = tvx * univ_lead_sec * ramp_xy
                            target_ly = tvy * univ_lead_sec * ramp_xy
                            l_mag = math.hypot(target_lx, target_ly)
                            if l_mag > 0.025:
                                sc_l = 0.025 / l_mag
                                target_lx *= sc_l
                                target_ly *= sc_l
                lx, ly, lz = target_lx, target_ly, target_lz

            # Slew-smooth feedforward lead transitions (including fast brake on reversal, smooth decay on stop/low-FPS)
            plx, ply, plz = plead
            if (lx != 0.0 or ly != 0.0 or lz != 0.0) or (plx != 0.0 or ply != 0.0 or plz != 0.0):
                reversing_xy = (
                    (target_lx == 0.0 and target_ly == 0.0)
                    and (
                        (plx * rvx + ply * rvy < 0.0)
                        or (plx * (new_x - prev[0]) + ply * (new_y - prev[1]) < 0.0)
                    )
                )
                slew_a = 0.85 if reversing_xy else self.LEAD_SLEW_ALPHA
                max_step_xy = 0.022 if reversing_xy else self.LEAD_MAX_STEP_XY
                dlx = slew_a * (lx - plx)
                dly = slew_a * (ly - ply)
                dlz = slew_a * (lz - plz)
                step_xy = math.hypot(dlx, dly)
                if step_xy > max_step_xy and step_xy > 1e-6:
                    sc_s = max_step_xy / step_xy
                    dlx *= sc_s
                    dly *= sc_s
                if abs(dlz) > self.LEAD_MAX_STEP_Z:
                    dlz = math.copysign(self.LEAD_MAX_STEP_Z, dlz)
                lx = plx + dlx
                ly = ply + dly
                lz = plz + dlz
                if abs(lx) < 1e-4 and abs(ly) < 1e-4 and target_lx == 0.0 and target_ly == 0.0:
                    lx = ly = 0.0
                if abs(lz) < 1e-4 and target_lz == 0.0:
                    lz = 0.0

            smoothed.append((new_x, new_y, new_z, new_conf))
            output_joints.append((new_x + lx, new_y + ly, new_z + lz, new_conf))
            next_vel.append((vx_hat, vy_hat, vz_hat))
            next_raw_vel.append((0.0, 0.0, 0.0) if (is_glitch or is_occluded) else (rvx, rvy, rvz))
            next_raw_acc_xy.append((0.0, 0.0) if (is_glitch or is_occluded) else (rax_xy, ray_xy))
            next_out_vel.append(((new_x - prev[0]) * inv_dt, (new_y - prev[1]) * inv_dt, (new_z - prev[2]) * inv_dt))
            next_trend.append((tvx, tvy, tvz))
            next_lead.append((lx, ly, lz))

        # Post-smoothing anatomical Elbow->Wrist forearm tether + Wrist->Hand & Ankle->Foot tether:
        # prevents decoupled EMA/lead/glitch damping from ever rubber-banding forearms (e.g. 22->35cm on fast wheels)
        # or collapsing/stretching hands & feet beyond the dancer's learned proportions.
        has_forearm_tether = (
            learned_forearm_length is not None and 0.16 <= float(learned_forearm_length) <= 0.42
        )
        if has_forearm_tether:
            lf = float(learned_forearm_length)
            if a_pose_locked:
                min_fore_tether = lf * 0.86
                max_fore_tether = lf * 1.12
                fore_pull_gain = 0.85
            else:
                min_fore_tether = lf * 0.78
                max_fore_tether = lf * 1.16
                fore_pull_gain = 0.70

        if learned_hand_length is not None and 0.05 <= float(learned_hand_length) <= 0.15:
            lh = float(learned_hand_length)
            min_hand_tether = max(0.045, lh * 0.76)
            max_hand_tether = max(0.095, lh * 1.24)
        else:
            min_hand_tether = 0.0
            max_hand_tether = 0.165

        for target_list in (smoothed, output_joints):
            if len(target_list) >= 12:
                for ei, wi, hi in ((5, 6, 7), (9, 10, 11)):
                    el, wr, hd = target_list[ei], target_list[wi], target_list[hi]
                    fdx, fdy, fdz = wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]
                    f_len = math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
                    if has_forearm_tether and 0.08 <= f_len <= 0.75:
                        if f_len > max_fore_tether or f_len < min_fore_tether:
                            target_f = max_fore_tether if f_len > max_fore_tether else min_fore_tether
                            corr_f = (f_len - target_f) * fore_pull_gain
                            inv_f = 1.0 / f_len
                            ux_f, uy_f, uz_f = fdx * inv_f, fdy * inv_f, fdz * inv_f
                            # Pull Elbow 55% toward Wrist (eliminating elbow lag) and Wrist 45% toward Elbow
                            de = corr_f * 0.55
                            dw = -corr_f * 0.45
                            el = (el[0] + ux_f * de, el[1] + uy_f * de, el[2] + uz_f * de, el[3])
                            wr = (wr[0] + ux_f * dw, wr[1] + uy_f * dw, wr[2] + uz_f * dw, wr[3])
                            hd = (hd[0] + ux_f * dw, hd[1] + uy_f * dw, hd[2] + uz_f * dw, hd[3])
                            target_list[ei] = el
                            target_list[wi] = wr
                            target_list[hi] = hd
                            fdx, fdy, fdz = wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]
                            f_len = math.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
                    if 0.06 <= f_len <= 0.65:
                        hdx, hdy, hdz = hd[0] - wr[0], hd[1] - wr[1], hd[2] - wr[2]
                        h_len = math.sqrt(hdx * hdx + hdy * hdy + hdz * hdz)
                        ux, uy, uz = fdx / f_len, fdy / f_len, fdz / f_len
                        changed = False
                        nhx, nhy, nhz = hd[0], hd[1], hd[2]
                        if h_len > max_hand_tether:
                            scale_h = max_hand_tether / h_len
                            nhx = wr[0] + hdx * scale_h
                            nhy = wr[1] + hdy * scale_h
                            nhz = wr[2] + hdz * scale_h
                            hdx, hdy, hdz = nhx - wr[0], nhy - wr[1], nhz - wr[2]
                            h_len = max_hand_tether
                            changed = True
                        elif min_hand_tether > 0.0 and h_len < min_hand_tether:
                            if h_len > 1e-4:
                                scale_h = min_hand_tether / h_len
                                nhx = wr[0] + hdx * scale_h
                                nhy = wr[1] + hdy * scale_h
                                nhz = wr[2] + hdz * scale_h
                            else:
                                nhx = wr[0] + ux * min_hand_tether
                                nhy = wr[1] + uy * min_hand_tether
                                nhz = wr[2] + uz * min_hand_tether
                            hdx, hdy, hdz = nhx - wr[0], nhy - wr[1], nhz - wr[2]
                            h_len = min_hand_tether
                            changed = True
                        if h_len > 1e-4:
                            align = (hdx * ux + hdy * uy + hdz * uz) / h_len
                            if align < -0.15:
                                target_len = max(0.06, min(max_hand_tether, h_len))
                                ex_x = wr[0] + ux * target_len
                                ex_y = wr[1] + uy * target_len
                                ex_z = wr[2] + uz * target_len
                                pull = min(1.0, (-0.15 - align) / 0.65)
                                nhx = nhx + (ex_x - nhx) * pull
                                nhy = nhy + (ex_y - nhy) * pull
                                nhz = nhz + (ex_z - nhz) * pull
                                changed = True
                        if changed:
                            target_list[hi] = (nhx, nhy, nhz, hd[3])
            if len(target_list) >= 20:
                if learned_foot_length is not None and 0.07 <= float(learned_foot_length) <= 0.24:
                    max_foot_tether = max(0.14, min(0.26, float(learned_foot_length) * 1.35))
                else:
                    max_foot_tether = 0.24
                for ai, fi in ((14, 15), (18, 19)):
                    ank, ft = target_list[ai], target_list[fi]
                    ftdx, ftdy, ftdz = ft[0] - ank[0], ft[1] - ank[1], ft[2] - ank[2]
                    ft_len = math.sqrt(ftdx * ftdx + ftdy * ftdy + ftdz * ftdz)
                    if ft_len > max_foot_tether:
                        scale_f = max_foot_tether / ft_len
                        target_list[fi] = (
                            ank[0] + ftdx * scale_f,
                            ank[1] + ftdy * scale_f,
                            ank[2] + ftdz * scale_f,
                            ft[3],
                        )

        # Post-tether physical velocity & acceleration ceiling for wrists/hands:
        # guarantees anatomical forearm/hand re-projection never injects >8.4 m/s or >17.8g XY /
        # >6.8g Z spikes into Legacy Lab's CurrentEnergyFactor, and keeps prev_out_vel synchronized.
        if len(smoothed) >= 12 and self.prev_joints is not None and len(self.prev_joints) >= 12:
            max_post_spd = self.CONFIRMED_LIMB_SPEED_MPS + 0.20  # 8.40 m/s
            max_post_vz = self.CONFIRMED_LIMB_Z_MPS + 0.05       # 3.85 m/s
            max_post_dv_xy = self.MAX_OUT_ACCEL_XY_COH_MPS2 * dt_sec
            max_post_dv_z = self.MAX_OUT_ACCEL_Z_COH_MPS2 * dt_sec
            for j_idx in (6, 7, 10, 11):
                prev_j = self.prev_joints[j_idx]
                povel_j = self.prev_out_vel[j_idx] if (self.prev_out_vel is not None and j_idx < len(self.prev_out_vel)) else (0.0, 0.0, 0.0)
                for is_out, t_list in ((False, smoothed), (True, output_joints)):
                    cur_j = t_list[j_idx]
                    ivx = (cur_j[0] - prev_j[0]) * inv_dt
                    ivy = (cur_j[1] - prev_j[1]) * inv_dt
                    ivz = (cur_j[2] - prev_j[2]) * inv_dt
                    clamped_post = False
                    # 1) Acceleration ceiling (XY and Z)
                    dvx_p = ivx - povel_j[0]
                    dvy_p = ivy - povel_j[1]
                    dv_xy_p = math.hypot(dvx_p, dvy_p)
                    if dv_xy_p > max_post_dv_xy and dv_xy_p > 1e-6:
                        sc_p = max_post_dv_xy / dv_xy_p
                        ivx = povel_j[0] + dvx_p * sc_p
                        ivy = povel_j[1] + dvy_p * sc_p
                        clamped_post = True
                    dvz_p = ivz - povel_j[2]
                    if abs(dvz_p) > max_post_dv_z:
                        ivz = povel_j[2] + math.copysign(max_post_dv_z, dvz_p)
                        clamped_post = True
                    # 2) Velocity ceiling (Z and total 3D)
                    if abs(ivz) > max_post_vz:
                        ivz = math.copysign(max_post_vz, ivz)
                        clamped_post = True
                    spd_p = math.sqrt(ivx * ivx + ivy * ivy + ivz * ivz)
                    if spd_p > max_post_spd and spd_p > 1e-6:
                        sc_v = max_post_spd / spd_p
                        ivx *= sc_v
                        ivy *= sc_v
                        ivz *= sc_v
                        clamped_post = True
                    if clamped_post:
                        t_list[j_idx] = (
                            prev_j[0] + ivx * dt_sec,
                            prev_j[1] + ivy * dt_sec,
                            prev_j[2] + ivz * dt_sec,
                            cur_j[3],
                        )
                    if not is_out:
                        next_out_vel[j_idx] = (ivx, ivy, ivz)

        # Apply short post-drop / post-gap soft-blend (~120 ms) to suppress 1-frame teleport velocity spikes
        if self._reacquire_blend_rem > 0.0 and self.prev_joints is not None and len(self.prev_joints) == len(output_joints):
            progress = min(1.0, max(0.35, 1.0 - (self._reacquire_blend_rem / max(0.02, self._reacquire_blend_total))))
            blended_out = []
            blended_sm = []
            for k in range(len(output_joints)):
                pj = self.prev_joints[k]
                oj = output_joints[k]
                sj = smoothed[k]
                blended_out.append((
                    pj[0] + progress * (oj[0] - pj[0]),
                    pj[1] + progress * (oj[1] - pj[1]),
                    pj[2] + progress * (oj[2] - pj[2]),
                    oj[3],
                ))
                blended_sm.append((
                    pj[0] + progress * (sj[0] - pj[0]),
                    pj[1] + progress * (sj[1] - pj[1]),
                    pj[2] + progress * (sj[2] - pj[2]),
                    sj[3],
                ))
            output_joints = blended_out
            smoothed = blended_sm
            self._reacquire_blend_rem = max(0.0, self._reacquire_blend_rem - dt_sec)

        self.prev_joints = smoothed
        self.prev_raw_joints = [tuple(j) for j in joints]
        self.prev_vel = next_vel
        self.prev_raw_vel = next_raw_vel
        self.prev_raw_acc_xy = next_raw_acc_xy
        self.prev_out_vel = next_out_vel
        self.trend_vel = next_trend
        self._prev_lead = next_lead
        return output_joints

    def apply_pixel(self, pixel_joints, frame_w=640, frame_h=480, dt=None):
        """
        Dynamic 2D pixel EMA smoothing for HUD preview skeleton rendering.
        Eliminates visual jitter on stationary poses while keeping fast dance swings instant.
        Normalized both by frame resolution diagonal and delta-time (dt).
        """
        if not pixel_joints:
            return pixel_joints

        # Mirror 3D arm anti-entanglement into the 2D preview skeleton so occluded back arms
        # stay visually distinct in the OpenCV tracking window as well.
        px_in = list(pixel_joints)
        if len(px_in) >= 12:
            if self._last_tick_swapped:
                px_in[5], px_in[9] = px_in[9], px_in[5]
                px_in[6], px_in[10] = px_in[10], px_in[6]
                px_in[7], px_in[11] = px_in[11], px_in[7]
            sh_w_px = max(24.0, math.hypot(px_in[8][0] - px_in[4][0], px_in[8][1] - px_in[4][1]))
            el_sep_px = math.hypot(px_in[5][0] - px_in[9][0], px_in[5][1] - px_in[9][1])
            wr_sep_px = math.hypot(px_in[6][0] - px_in[10][0], px_in[6][1] - px_in[10][1])
            # Continuously cache clean separated 2D arm offsets relative to each shoulder (high-conf only)
            if self._entangled_arm is None and el_sep_px >= sh_w_px * 0.65 and wr_sep_px >= sh_w_px * 0.60:
                for side, sh_i, ids in (("left", 4, (5, 6, 7)), ("right", 8, (9, 10, 11))):
                    if min(px_in[ids[0]][2], px_in[ids[1]][2]) >= 0.70:
                        sh_p = px_in[sh_i]
                        self._last_clean_px_arm_offsets[side] = tuple(
                            (float(px_in[j_id][0]) - float(sh_p[0]), float(px_in[j_id][1]) - float(sh_p[1]))
                            for j_id in ids
                        )

            if self._entangled_arm in ("left", "right"):
                sh_i = 4 if self._entangled_arm == "left" else 8
                opp_sh_i = 8 if self._entangled_arm == "left" else 4
                ids = (5, 6, 7) if self._entangled_arm == "left" else (9, 10, 11)
                if self._entangled_px_anchor is None:
                    prev_px = self.prev_pixel_joints
                    prev_clean = False
                    if prev_px is not None and len(prev_px) >= 12:
                        p_el_sep = math.hypot(prev_px[5][0] - prev_px[9][0], prev_px[5][1] - prev_px[9][1])
                        p_wr_sep = math.hypot(prev_px[6][0] - prev_px[10][0], prev_px[6][1] - prev_px[10][1])
                        prev_clean = (p_el_sep >= sh_w_px * 0.65 and p_wr_sep >= sh_w_px * 0.60)
                    if prev_clean:
                        psh = prev_px[sh_i]
                        self._entangled_px_anchor = tuple(
                            (prev_px[j_id][0] - psh[0], prev_px[j_id][1] - psh[1])
                            for j_id in ids
                        )
                    elif self._entangled_arm in self._last_clean_px_arm_offsets:
                        self._entangled_px_anchor = self._last_clean_px_arm_offsets[self._entangled_arm]
                    else:
                        # Natural behind-back anchor on this arm's own shoulder side (screen space)
                        lat = 1.0 if (px_in[sh_i][0] >= px_in[opp_sh_i][0]) else -1.0
                        self._entangled_px_anchor = (
                            (lat * sh_w_px * 0.22, sh_w_px * 0.68),
                            (lat * sh_w_px * 0.08, sh_w_px * 1.05),
                            (-lat * sh_w_px * 0.05, sh_w_px * 1.15),
                        )
                if self._entangled_px_anchor is not None:
                    sh = px_in[sh_i]
                    for j_id, (ox, oy) in zip(ids, self._entangled_px_anchor, strict=False):
                        px_in[j_id] = (int(round(sh[0] + ox)), int(round(sh[1] + oy)), 0.28)
            else:
                self._entangled_px_anchor = None

        now = time.perf_counter()
        if self.prev_pixel_joints is None or len(self.prev_pixel_joints) != len(px_in):
            self.prev_pixel_joints = [(float(p[0]), float(p[1]), float(p[2])) for p in px_in]
            self.last_pixel_time = now
            return [(int(round(p[0])), int(round(p[1])), float(p[2])) for p in px_in]

        if dt is None:
            if self.last_pixel_time is not None:
                raw_dt = now - self.last_pixel_time
                dt_sec = self.REF_DT if raw_dt < 0.002 else min(0.10, max(0.004, raw_dt))
            else:
                dt_sec = self.REF_DT
        else:
            dt_sec = min(0.10, max(0.004, float(dt)))
        self.last_pixel_time = now

        dt_scale = self.REF_DT / dt_sec
        diag = max(320.0, math.hypot(frame_w, frame_h))
        # Speed threshold in normalized screen diagonal units (~5% of screen diagonal per 30Hz tick)
        px_threshold = max(0.025, self.speed_threshold * 0.35)

        smoothed_float = []
        smoothed_int = []
        for i, (curr, prev) in enumerate(zip(px_in, self.prev_pixel_joints, strict=False)):
            dx = (curr[0] - prev[0]) / diag
            dy = (curr[1] - prev[1]) / diag
            norm_speed = math.hypot(dx, dy) * dt_scale

            ratio = min(1.0, max(0.0, norm_speed / px_threshold))
            alpha_ref = self.base_alpha + ratio * (self.alpha_fast - self.base_alpha)

            if i in EXTREMITY_JOINTS:
                alpha_ref = min(0.96, alpha_ref * 1.25)

            eff_alpha = self._dt_adjusted_alpha(alpha_ref, dt_sec)

            nx = prev[0] + eff_alpha * (curr[0] - prev[0])
            ny = prev[1] + eff_alpha * (curr[1] - prev[1])
            nconf = float(curr[2])
            smoothed_float.append((nx, ny, nconf))
            smoothed_int.append((int(round(nx)), int(round(ny)), nconf))

        self.prev_pixel_joints = smoothed_float
        return smoothed_int


__all__ = [
    "avg",
    "lerp",
    "KINECT_CONNECTIONS",
    "EXTREMITY_JOINTS",
    "HandAnchorFilter",
    "AdaptiveSmoother",
    "SkeletonCalibrator",
    "CameraSpaceXTracker",
    "apply_camera_space_translation",
    "CameraSpaceYTracker",
    "apply_camera_space_y_translation",
    "apply_slot_snap",
]
