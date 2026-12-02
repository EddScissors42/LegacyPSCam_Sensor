"""
Kinematic & Geometric Filters for Legacy PSCam Sensor.
Provides Hand Anchor Extrapolation, Adaptive Dynamic EMA Smoothing,
Multi-Tier Skeleton Height Calibration, Lateral Slot Selection, and FaceFollow PTZ.
"""
from __future__ import annotations

import math
import time
from typing import Optional
import numpy as np
import cv2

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
    VEL_DEADZONE = 0.010       # Backwards-compatible constant
    VEL_DEADZONE_XY = 0.055    # m/s on filtered XY velocity (smooth slow-move entry without stick-slip)
    VEL_DEADZONE_Z = 0.110     # m/s on filtered Z velocity (strong monocular Z stillness clamp)
    JITTER_RADIUS_XY = 0.015   # m: soft resting hysteresis radius (Kinect-grade stillness damping)
    JITTER_RADIUS_Z = 0.020    # m: soft resting hysteresis radius in Z
    D_CUTOFF_XY = 1.00         # Hz: derivative low-pass cutoff for XY (strongly rejects alternating jitter)
    D_CUTOFF_Z = 0.80          # Hz: derivative LPF for Z (suppresses monocular Z force spikes -> prevents PERFECT_MALUS)
    BETA_XY = 3.00             # Hz / (m/s): responsive continuous tracking with calm light-move energy
    BETA_Z = 2.05              # Hz / (m/s): preserves coherent frontal Z energy while staying calm on noise
    TREND_GAIN_XY = 0.71       # Critically damped Holt trend gain for XY (<16ms slow-ramp lag, 0 overshoot)
    TREND_GAIN_Z = 0.30        # Conservative Holt trend gain for Z depth
    FAST_ATTACK_MPS = 2.35     # m/s: instantaneous attack threshold for body/elbow swings
    HAND_PERCUSSIVE_XY_MPS = 1.40  # m/s: coherent rapid fist-to-palm XY punch attack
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
    CONFIRMED_LIMB_Z_MPS = 3.80
    # Output acceleration limiter (Kinect-grade physical rigidity for Legacy Lab CurrentEnergyFactor):
    # caps unconfirmed/noisy 1-frame acceleration bursts (~5.7g XY / ~3.4g Z) and enforces a physical
    # upper ceiling (~17.8g XY / ~6.8g Z) so 20-44g landmark snaps never pass while real 6 m/s whips stay intact.
    MAX_OUT_ACCEL_XY_UNCONF_MPS2 = 56.0  # ~5.7g cap on unconfirmed light/medium XY twitches
    MAX_OUT_ACCEL_XY_COH_MPS2 = 175.0    # ~17.8g physical ceiling on coherent fast XY swings & sharp attacks
    MAX_OUT_ACCEL_Z_UNCONF_MPS2 = 33.4   # ~3.4g cap on unconfirmed 1-frame monocular Z snaps
    MAX_OUT_ACCEL_Z_COH_MPS2 = 66.7      # ~6.8g physical ceiling on sustained coherent Z punches/kicks
    LEAD_SEC_DEFAULT = 0.000   # Default 0ms: 2nd-order Holt trend already cancels lag without force spikes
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
    JERK_ATTACK_XY_MPS3 = 450.0
    JERK_ATTACK_MIN_CONF = 0.65
    JERK_ATTACK_MIN_SPEED_XY = 1.50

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
        # Depth-Layered Arm Crossover Coasting (Front Layer free, Back Layer coasts in own Z layer)
        self._prev_sep_arm_rel = {}
        self._prev_sep_arm_vel = {}
        self._layer_back_side = None
        self._layer_back_rel = None
        self._layer_back_vel = None
        self._layer_back_lens = None
        self._layer_age = 0.0
        self._layer_unlock_streak = 0
        self._just_unlocked_layer_side = None

    def reset(self):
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
        self._prev_sep_arm_rel = {}
        self._prev_sep_arm_vel = {}
        self._layer_back_side = None
        self._layer_back_rel = None
        self._layer_back_vel = None
        self._layer_back_lens = None
        self._layer_age = 0.0
        self._layer_unlock_streak = 0
        self._just_unlocked_layer_side = None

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
            for j_id, off in zip(ids, self._entangled_anchor):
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

            sh, el, wr, hd = out[sh_i], out[el_i], out[wr_i], out[hd_i]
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
        Depth-Layered Arm Crossover Coasting (Front Layer vs Back Layer, < 0.03 ms/frame):
        Prevents MediaPipe from fusing the occluded back wrist onto the front hand during
        frontal cross-body digging/churning/rolling moves (e.g. Thumbs `thumbs_swim`):
          - Classifies Front Layer (closer Z, higher conf -> 100% free) vs Back Layer
            (deeper Z, closer to chest).
          - While wrists overlap in camera XY (`< 12 cm`) during a moving crossover, coasts
            the Back Layer along its own pre-overlap velocity in its own Z layer
            (`z_back >= z_front + 8 cm`) with rigid bone lengths (up to ~220 ms max).
          - On separation (`>= 14 cm`), performs post-crossover Left<->Right identity
            disambiguation and releases smoothly (`50% -> 100%`).
        """
        self._just_unlocked_layer_side = None
        prev = self.prev_joints
        if prev is None or len(joints) < 12 or len(prev) < 12:
            return joints
        if self._entangled_arm is not None or self._rear_occ_anchor:
            self._layer_back_side = None
            return joints

        out = list(joints)
        inv_dt = 1.0 / max(1e-4, dt_sec)
        torso_z_ref = out[0][2]

        def _v3_len(v) -> float:
            return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

        def _v3_sub(a, b):
            return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

        def _v3_add(a, b):
            return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

        def _clamp_v(v, max_mps: float):
            s = _v3_len(v)
            if s > max_mps and s > 1e-6:
                sc = max_mps / s
                return (v[0] * sc, v[1] * sc, v[2] * sc)
            return v

        def _reproject_rel(el_r, wr_r, hd_r, lens):
            l_up, l_fo, l_ha = lens
            e_dir = self._vec3_norm(el_r)
            if e_dir is not None and l_up >= 0.10:
                el_r = (e_dir[0] * l_up, e_dir[1] * l_up, e_dir[2] * l_up)
            f_dir = self._vec3_norm(_v3_sub(wr_r, el_r))
            if f_dir is not None and l_fo >= 0.10:
                wr_r = (el_r[0] + f_dir[0] * l_fo, el_r[1] + f_dir[1] * l_fo, el_r[2] + f_dir[2] * l_fo)
            h_dir = self._vec3_norm(_v3_sub(hd_r, wr_r))
            if h_dir is not None and l_ha >= 0.04:
                hd_r = (wr_r[0] + h_dir[0] * l_ha, wr_r[1] + h_dir[1] * l_ha, wr_r[2] + h_dir[2] * l_ha)
            return (el_r, wr_r, hd_r)

        wr_sep_xy = math.hypot(out[6][0] - out[10][0], out[6][1] - out[10][1])

        if self._layer_back_side is None:
            # While wrists are separated (>= 12 cm), cache filtered shoulder-relative velocities per arm
            if wr_sep_xy >= 0.12:
                for side, sh_i, ids in (("left", 4, (5, 6, 7)), ("right", 8, (9, 10, 11))):
                    sh = out[sh_i]
                    cur_rel = tuple((out[j][0] - sh[0], out[j][1] - sh[1], out[j][2] - sh[2]) for j in ids)
                    prev_rel = self._prev_sep_arm_rel.get(side)
                    if prev_rel is not None:
                        prev_v = self._prev_sep_arm_vel.get(side, ((0.0, 0.0, 0.0),) * 3)
                        new_v = []
                        for k in range(3):
                            rv = _clamp_v(
                                (
                                    (cur_rel[k][0] - prev_rel[k][0]) * inv_dt,
                                    (cur_rel[k][1] - prev_rel[k][1]) * inv_dt,
                                    (cur_rel[k][2] - prev_rel[k][2]) * inv_dt,
                                ),
                                2.20,
                            )
                            new_v.append((
                                prev_v[k][0] * 0.50 + rv[0] * 0.50,
                                prev_v[k][1] * 0.50 + rv[1] * 0.50,
                                prev_v[k][2] * 0.50 + rv[2] * 0.50,
                            ))
                        self._prev_sep_arm_vel[side] = tuple(new_v)
                    self._prev_sep_arm_rel[side] = cur_rel
                return out

            # Overlap entry check: wrists overlap in XY (< 12 cm) in front of the torso during active motion
            if out[6][2] >= torso_z_ref - 0.04 or out[10][2] >= torso_z_ref - 0.04:
                return out

            vl_all = self._prev_sep_arm_vel.get("left")
            vr_all = self._prev_sep_arm_vel.get("right")
            if vl_all is None or vr_all is None:
                return out

            vwl, vwr = vl_all[1], vr_all[1]
            spd_wl = _v3_len(vwl)
            spd_wr = _v3_len(vwr)
            if max(spd_wl, spd_wr) < 0.45:
                return out

            # Require either divergent/opposing crossover velocities OR sudden fusion jump/conf drop
            v_cos = 1.0
            if spd_wl >= 0.15 and spd_wr >= 0.15:
                v_cos = self._vec3_dot(vwl, vwr) / (spd_wl * spd_wr)
            jump_l = math.hypot(out[6][0] - prev[6][0], out[6][1] - prev[6][1])
            jump_r = math.hypot(out[10][0] - prev[10][0], out[10][1] - prev[10][1])
            conf_l = min(out[5][3], out[6][3])
            conf_r = min(out[9][3], out[10][3])
            divergent_cross = (v_cos < 0.45)
            sudden_fusion = (wr_sep_xy < 0.10) and (max(jump_l, jump_r) > 0.11 or abs(conf_l - conf_r) >= 0.12)
            if not (divergent_cross or sudden_fusion):
                return out

            # Classify Front Layer (closer to camera = smaller Z, higher conf) vs Back Layer (deeper Z)
            back_score_l = (
                (prev[6][2] - prev[10][2]) * 2.5
                + (conf_r - conf_l) * 0.6
                + (jump_l - jump_r) * 0.8
            )
            back_side = "left" if back_score_l >= 0.0 else "right"
            b_sh, b_el, b_wr, b_hd = (4, 5, 6, 7) if back_side == "left" else (8, 9, 10, 11)
            psh = prev[b_sh]
            rel0 = tuple((prev[j][0] - psh[0], prev[j][1] - psh[1], prev[j][2] - psh[2]) for j in (b_el, b_wr, b_hd))
            l_up = _v3_len(rel0[0])
            l_fo = _v3_len(_v3_sub(rel0[1], rel0[0]))
            l_ha = _v3_len(_v3_sub(rel0[2], rel0[1]))

            self._layer_back_side = back_side
            self._layer_back_rel = rel0
            self._layer_back_vel = vl_all if back_side == "left" else vr_all
            self._layer_back_lens = (l_up, l_fo, l_ha)
            self._layer_age = 0.0
            self._layer_unlock_streak = 0

        # Active Depth-Layer Coasting on Back Layer (Front Layer remains 100% untouched!)
        back_side = self._layer_back_side
        b_sh, b_el, b_wr, b_hd = (4, 5, 6, 7) if back_side == "left" else (8, 9, 10, 11)
        f_sh, f_el, f_wr, f_hd = (8, 9, 10, 11) if back_side == "left" else (4, 5, 6, 7)

        self._layer_age += dt_sec
        el_r, wr_r, hd_r = self._layer_back_rel
        vel_b = self._layer_back_vel
        lens_b = self._layer_back_lens

        # Coast along Back Layer's own pre-crossover velocity (damped smoothly over ~110 ms)
        el_r = _v3_add(el_r, (vel_b[0][0] * dt_sec, vel_b[0][1] * dt_sec, vel_b[0][2] * dt_sec))
        wr_r = _v3_add(wr_r, (vel_b[1][0] * dt_sec, vel_b[1][1] * dt_sec, vel_b[1][2] * dt_sec))
        hd_r = _v3_add(hd_r, (vel_b[2][0] * dt_sec, vel_b[2][1] * dt_sec, vel_b[2][2] * dt_sec))
        decay = math.exp(-dt_sec / 0.11)
        self._layer_back_vel = tuple((v[0] * decay, v[1] * decay, v[2] * decay) for v in vel_b)
        el_r, wr_r, hd_r = _reproject_rel(el_r, wr_r, hd_r, lens_b)

        # Enforce depth-layer separation: Back Layer wrist stays >= 8 cm behind Front Layer wrist
        sh_b = out[b_sh]
        front_wr_z = out[f_wr][2]
        min_back_z = min(torso_z_ref + 0.04, front_wr_z + 0.08)
        coasted_wr_z = sh_b[2] + wr_r[2]
        if coasted_wr_z < min_back_z:
            dz_push = min_back_z - coasted_wr_z
            wr_r = (wr_r[0], wr_r[1], wr_r[2] + dz_push)
            hd_r = (hd_r[0], hd_r[1], hd_r[2] + dz_push)
            el_r, wr_r, hd_r = _reproject_rel(el_r, wr_r, hd_r, lens_b)
        self._layer_back_rel = (el_r, wr_r, hd_r)

        coasted_wr_w = (sh_b[0] + wr_r[0], sh_b[1] + wr_r[1], sh_b[2] + wr_r[2])

        # Exit check: wrists separated again (>= 14 cm) OR max coast timeout (220 ms)
        if wr_sep_xy >= 0.14:
            # Post-crossover identity disambiguation: undo Left<->Right swap if arms emerged flipped
            straight_err = (
                math.hypot(out[b_wr][0] - coasted_wr_w[0], out[b_wr][1] - coasted_wr_w[1])
                + math.hypot(out[f_wr][0] - prev[f_wr][0], out[f_wr][1] - prev[f_wr][1])
            )
            swapped_err = (
                math.hypot(out[f_wr][0] - coasted_wr_w[0], out[f_wr][1] - coasted_wr_w[1])
                + math.hypot(out[b_wr][0] - prev[f_wr][0], out[b_wr][1] - prev[f_wr][1])
            )
            if straight_err >= 0.14 and swapped_err < straight_err * 0.55:
                out[5], out[9] = out[9], out[5]
                out[6], out[10] = out[10], out[6]
                out[7], out[11] = out[11], out[7]
                self._last_tick_swapped = True

            self._layer_unlock_streak += 1
            if self._layer_unlock_streak >= 2:
                self._layer_back_side = None
                self._layer_back_rel = None
                self._layer_back_vel = None
                self._layer_back_lens = None
                self._layer_unlock_streak = 0
                self._just_unlocked_layer_side = back_side
                return out
            blend = 0.50  # C1-smooth 50% halfway release on 1st separated frame
        elif self._layer_age >= 0.22:
            self._layer_back_side = None
            self._layer_back_rel = None
            self._layer_back_vel = None
            self._layer_back_lens = None
            self._layer_unlock_streak = 0
            self._just_unlocked_layer_side = back_side
            return out
        else:
            self._layer_unlock_streak = 0
            blend = 0.85

        for j_id, rel_j in ((b_el, el_r), (b_wr, wr_r), (b_hd, hd_r)):
            anc = (sh_b[0] + rel_j[0], sh_b[1] + rel_j[1], sh_b[2] + rel_j[2], max(out[j_id][3], 0.45))
            raw_j = out[j_id]
            bl = lerp(raw_j, anc, blend)
            out[j_id] = (bl[0], bl[1], bl[2], max(raw_j[3], 0.45))

        return out

    def update_base_alpha(self, alpha):
        self.base_alpha = float(alpha)

    @staticmethod
    def _cutoff_alpha(cutoff_hz: float, dt_sec: float) -> float:
        """Exact continuous-time low-pass smoothing factor: 1 - exp(-2 * pi * fc * dt)."""
        fc = max(0.05, float(cutoff_hz))
        return 1.0 - math.exp(-2.0 * math.pi * fc * dt_sec)

    @classmethod
    def _dt_adjusted_alpha(cls, alpha_at_ref: float, dt_sec: float) -> float:
        """
        Converts a reference-tick (30 Hz) EMA smoothing factor into the mathematically
        equivalent continuous-time factor for step size `dt_sec`:
            eff_alpha = 1 - (1 - alpha_ref) ** (dt_sec / REF_DT)
        At 30 FPS (`dt_sec == REF_DT`), returns `alpha_at_ref` identically.
        At 60/120 FPS, preserves the exact same physical smoothing time constant.
        """
        a = min(0.99, max(0.0, float(alpha_at_ref)))
        if abs(dt_sec - cls.REF_DT) < 1e-6:
            return a
        return 1.0 - (1.0 - a) ** (dt_sec / cls.REF_DT)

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
        if (
            self._just_unlocked_arm == "left"
            or "left" in self._just_unlocked_occ_sides
            or self._just_unlocked_layer_side == "left"
        ):
            unlocked_ids.update((5, 6, 7))
        if (
            self._just_unlocked_arm == "right"
            or "right" in self._just_unlocked_occ_sides
            or self._just_unlocked_layer_side == "right"
        ):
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
            # Stationary-XY monocular Z-flip brake: a limb held nearly still in XY (< 0.50 m/s)
            # cannot physically flip backward PAST the shoulder/torso plane (+Z depth-sign inversion),
            # while genuine frontal jabs & pull-backs in front of the chest stay 100% full-energy.
            if speed_xy < 0.50 and dz > 0.0 and i in (5, 6, 7, 9, 10, 11):
                sh_ref_z = joints[4][2] if i in (5, 6, 7) else joints[8][2]
                if curr[2] > sh_ref_z + 0.03 or (prev[2] < sh_ref_z - 0.15 and curr[2] > prev[2] + 0.14):
                    limit_z = min(limit_z, 1.65)

            clamped_dx, clamped_dy, clamped_dz = dx, dy, dz
            clamped_z = False
            clamped_xy = False
            if speed_z > limit_z and abs(dz) > 1e-6:
                clamped_dz = math.copysign(limit_z * dt_sec, dz)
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
    ):
        now = time.perf_counter()
        if self.prev_joints is None or len(self.prev_joints) != len(joints):
            self.prev_joints = [tuple(j) for j in joints]
            self.prev_raw_joints = [tuple(j) for j in joints]
            self.prev_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.prev_raw_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.prev_raw_acc_xy = [(0.0, 0.0) for _ in joints]
            self.prev_out_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self.trend_vel = [(0.0, 0.0, 0.0) for _ in joints]
            self._prev_lead = [(0.0, 0.0, 0.0) for _ in joints]
            self._dt_ema = None
            self._last_effective_lead_sec = 0.0
            self.last_time = now
            self._update_spin_state(joints, self.REF_DT)
            self._update_torso_frame(joints, self.REF_DT)
            # Seed clean arm-offset cache on initial frame in local torso/shoulder frame
            if len(joints) >= 12:
                el_xy0 = math.hypot(joints[5][0] - joints[9][0], joints[5][1] - joints[9][1])
                wr_xy0 = math.hypot(joints[6][0] - joints[10][0], joints[6][1] - joints[10][1])
                for side, sh_i, ids in (("left", 4, (5, 6, 7)), ("right", 8, (9, 10, 11))):
                    sh_p = joints[sh_i]
                    if wr_xy0 >= 0.12:
                        self._prev_sep_arm_rel[side] = tuple(
                            (joints[j_id][0] - sh_p[0], joints[j_id][1] - sh_p[1], joints[j_id][2] - sh_p[2])
                            for j_id in ids
                        )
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
                # If called in a tight synthetic burst (< 2ms), treat as reference tick
                dt_sec = self.REF_DT if raw_dt < 0.002 else min(0.10, max(0.004, raw_dt))
            else:
                dt_sec = self.REF_DT
        else:
            dt_sec = min(0.10, max(0.004, float(dt)))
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
        if self.latency_lead_sec > 1e-4:
            fps_scale = max(
                0.0,
                min(
                    1.0,
                    (self.LEAD_ZERO_FPS_DT - self._dt_ema) / max(1e-6, self.LEAD_ZERO_FPS_DT - self.LEAD_FULL_FPS_DT),
                ),
            )
            lead_sec = self.latency_lead_sec * fps_scale
        else:
            lead_sec = 0.0
        self._last_effective_lead_sec = lead_sec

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
        for i, (curr, prev, prev_raw, pvel, prvel, pracc, povel, tvel, plead) in enumerate(zip(joints, self.prev_joints, prev_raw_list, prev_vel_list, prev_rvel_list, prev_racc_list, prev_ovel_list, trend_vel_list, prev_lead_list)):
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
                    # - Unconfirmed light/medium UPWARD twitches (<3.5 m/s) stay clamped at ~5.7g (56 m/s^2).
                    # - Active braking/stops (decelerating toward rest) and coherent fast swings respect the
                    #   full ~17.8g physical ceiling so crisp staccato endpoints never coast/overshoot past stop.
                    prev_out_vxy = math.hypot(povel[0], povel[1])
                    is_braking_xy = (inst_vxy < prev_out_vxy * 0.95) or (raw_speed_xy < 0.35 and inst_vxy <= prev_out_vxy)
                    max_ax_xy = (
                        self.MAX_OUT_ACCEL_XY_UNCONF_MPS2
                        if ((not xy_dir_coherent) and (not sharp_attack_xy) and (not is_braking_xy) and raw_speed_xy < 3.5)
                        else self.MAX_OUT_ACCEL_XY_COH_MPS2
                    )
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
                    max_ax_z = (
                        self.MAX_OUT_ACCEL_Z_COH_MPS2
                        if (z_dir_coherent or is_braking_z)
                        else self.MAX_OUT_ACCEL_Z_UNCONF_MPS2
                    )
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
            min_fore_tether = lf * 0.78
            max_fore_tether = lf * 1.16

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
                            corr_f = (f_len - target_f) * 0.70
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
                            if align < 0.05:
                                target_len = max(0.06, min(max_hand_tether, h_len))
                                ex_x = wr[0] + ux * target_len
                                ex_y = wr[1] + uy * target_len
                                ex_z = wr[2] + uz * target_len
                                pull = min(1.0, (0.05 - align) / 0.65)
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
                    for j_id, (ox, oy) in zip(ids, self._entangled_px_anchor):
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
        for i, (curr, prev) in enumerate(zip(px_in, self.prev_pixel_joints)):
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


class SkeletonCalibrator:
    """
    Calibrates skeleton height and coordinate frame to match Just Dance Kinect v1 expectations.
    - MediaPipe Y is positive downwards -> Inverted to positive upwards.
    - Hip Center is mapped to Y = 0.0m.
    - Depth baseline is placed at Z = 2.0m.
    - Height normalized to target_height_m (default 1.75m).
    - Multi-Tier Calibration:
        Tier 1: Full-body (Head to Ankles)
        Tier 2: Flexible Torso (Head to Hips)
        Tier 3: Upper-Body / Desk framing (Head to Shoulders)
    """
    def __init__(self, target_height_m=1.75, cfg=None):
        self.target_height_m = float(target_height_m)
        self.cfg = cfg or {}
        self.is_calibrated = False
        self.calibration_tier = "none"  # "full_body", "flexible_torso", "upper_body"
        self.scale = 1.15               # Default human proportion scale
        self.origin = [0.0, 0.0, 0.0]
        self.stereo_baseline_z = None   # Smoothed metric baseline Z from stereo triangulation
        self._head_z_ema = None         # Stabilized monocular Head Z (prevents Just Dance face box zoom breathing)
        self._scale_samples = 0         # Progressive upright full-body scale refinement count
        self._stereo_lean_z_ema = 0.0   # Smoothed forward/backward torso lean (shoulders Z - hips Z)
        self._last_raw_torso_z = None   # Persistent torso stereo Z reference for express wrist-only ticks
        self._stereo_limb_corr = {5: 0.0, 6: 0.0, 9: 0.0, 10: 0.0}  # Soft temporal Z correction for elbows/wrists
        self._stereo_limb_streak = {5: 0, 6: 0, 9: 0, 10: 0}        # 2-frame consistency gate against single-frame pops
        self._stereo_limb_hold = {5: 0, 6: 0, 9: 0, 10: 0}          # 0.5s stereo->mono bias hold across plain shirts
        self.camera_pitch_rad = 0.0     # Auto-estimated camera tilt angle (rad) for gravity/floor leveling
        self._pitch_samples = []        # Upright standing pitch buffer (median-filtered, locked after ~40 frames)

    @property
    def camera_pitch_deg(self) -> float:
        return math.degrees(self.camera_pitch_rad)

    def reset(self):
        self.is_calibrated = False
        self.calibration_tier = "none"
        self.scale = 1.15
        self.origin = [0.0, 0.0, 0.0]
        self.stereo_baseline_z = None
        self._head_z_ema = None
        self._scale_samples = 0
        self._stereo_lean_z_ema = 0.0
        self._last_raw_torso_z = None
        self._stereo_limb_corr = {5: 0.0, 6: 0.0, 9: 0.0, 10: 0.0}
        self._stereo_limb_streak = {5: 0, 6: 0, 9: 0, 10: 0}
        self._stereo_limb_hold = {5: 0, 6: 0, 9: 0, 10: 0}
        self.camera_pitch_rad = 0.0
        self._pitch_samples = []

    def observe_camera_pitch(self, joints, stereo_depths=None) -> bool:
        """
        Continuously estimates camera tilt angle (pitch around X) from clean upright standing frames
        so a high TV-mounted or low desk-mounted camera produces a gravity-level Kinect skeleton
        aligned with `vFloorClipPlane = (0, 1, 0, 0)`.
        When PlayStation 4 Camera `stereo_depths` include both shoulders and ankles (or hips),
        prefers true physical dual-sensor metric Z difference for exact TV-mount pitch leveling.
        """
        if not joints or len(joints) < 20:
            return False
        hip = joints[0]
        sh_c = joints[2]
        head = joints[3]
        sh_l = joints[4]
        sh_r = joints[8]
        if min(hip[3], sh_c[3], head[3], sh_l[3], sh_r[3]) < 0.55:
            return False
        # Require level shoulders and frontal stance (reject sideways turns / deep side bends)
        if abs(sh_l[1] - sh_r[1]) > 0.10 or abs(sh_r[0] - sh_l[0]) < 0.18:
            return False

        depth_gain = float(self.cfg.get('depth_gain', 0.78))
        ank_l = joints[14]
        ank_r = joints[18]
        use_full = (
            ank_l[3] >= 0.55 and ank_r[3] >= 0.55
            and abs(ank_l[1] - ank_r[1]) <= 0.12
        )
        used_stereo_pitch = False
        if stereo_depths and use_full:
            # Metric Stereo Auto-Pitch (PS4 Camera exclusive): measure true vertical vs depth slope
            # between triangulated shoulders and ankles in physical meters.
            sh_zs = [stereo_depths[j][2] for j in (2, 4, 8) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
            sh_ys = [stereo_depths[j][1] for j in (2, 4, 8) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
            ank_zs = [stereo_depths[j][2] for j in (14, 18) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
            ank_ys = [stereo_depths[j][1] for j in (14, 18) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
            if sh_zs and len(ank_zs) == 2:
                dy_s = float(np.median(sh_ys)) - float(np.median(ank_ys))
                if dy_s >= 0.85:
                    dy_k = dy_s
                    dz_k = float(np.median(sh_zs)) - float(np.median(ank_zs))
                    used_stereo_pitch = True

        if not used_stereo_pitch:
            if use_full:
                base_y = (ank_l[1] + ank_r[1]) * 0.5
                base_z = (ank_l[2] + ank_r[2]) * 0.5
                dy_k = -(sh_c[1] - base_y)
                if dy_k < 0.85:
                    return False
                dz_k = (sh_c[2] - base_z) * depth_gain
            else:
                if len(self._pitch_samples) >= 40:
                    return False
                dy_k = -(sh_c[1] - hip[1])
                if dy_k < 0.35:
                    return False
                dz_k = (sh_c[2] - hip[2]) * depth_gain

        raw_pitch = math.atan2(dz_k, dy_k)
        # Reject extreme bends/squats (> 26 deg); clamp accepted camera tilt to +-22 deg
        if abs(raw_pitch) > 0.454:
            return False
        clamped_pitch = max(-0.384, min(0.384, raw_pitch))

        if len(self._pitch_samples) < 40:
            self._pitch_samples.append(clamped_pitch)
            if len(self._pitch_samples) >= 8:
                ordered = sorted(self._pitch_samples)
                med = ordered[len(ordered) // 2]
                target = 0.0 if abs(med) < 0.0436 else med
                self.camera_pitch_rad = 0.82 * self.camera_pitch_rad + 0.18 * target
                return True
            return False

        # Continuous ultra-calm pitch adaptation on clean upright full-body frames
        target = 0.0 if abs(clamped_pitch) < 0.0436 else clamped_pitch
        if abs(target - self.camera_pitch_rad) <= 0.18:
            self.camera_pitch_rad = 0.99 * self.camera_pitch_rad + 0.01 * target
            return True
        return False

    def refine_full_body_scale(self, joints) -> bool:
        """
        Gently refines full-body height scale over the first ~30 clean upright standing frames
        so an initial leaned/mid-step entry frame never permanently biases skeleton proportions.
        """
        if not self.is_calibrated or self.calibration_tier != "full_body" or self._scale_samples >= 30:
            return False
        head = joints[3]
        hip = joints[0]
        sh_l = joints[4]
        sh_r = joints[8]
        ank_l = joints[14]
        ank_r = joints[18]
        if min(head[3], hip[3], sh_l[3], sh_r[3], ank_l[3], ank_r[3]) < 0.50:
            return False
        # Require reasonably upright posture (shoulders level and head clearly above hips)
        if abs(sh_l[1] - sh_r[1]) > 0.12 or (hip[1] - head[1]) < 0.45:
            return False
        ank_mid = (
            (ank_l[0] + ank_r[0]) * 0.5,
            (ank_l[1] + ank_r[1]) * 0.5,
            (ank_l[2] + ank_r[2]) * 0.5,
        )
        raw_height = math.sqrt(
            (head[0] - ank_mid[0]) ** 2 +
            (head[1] - ank_mid[1]) ** 2 +
            (head[2] - ank_mid[2]) ** 2
        )
        if 1.25 <= raw_height <= 2.35:
            target_scale = float(np.clip(self.target_height_m / raw_height, 0.82, 1.42))
            self.scale = 0.90 * self.scale + 0.10 * target_scale
            self._scale_samples += 1
            return True
        return False

    def refine_scale_from_composite_height(self, composite_height_m: Optional[float]) -> bool:
        """
        Posture-invariant continuous scale refinement using the sum of individually learned
        anatomical bone lengths (`head_neck + torso + thigh + calf`).
        Immune to squats/kicks/raised arms and nudges `self.scale` ultracalmly (`alpha=0.006`)
        toward `target_height_m` (1.75m) if initial calibration occurred in a crouched/partial pose.
        """
        if not self.is_calibrated or composite_height_m is None:
            return False
        ch = float(composite_height_m)
        if not (1.25 <= ch <= 2.35):
            return False
        ratio = max(0.88, min(1.12, self.target_height_m / ch))
        if abs(ratio - 1.0) < 0.015:
            return False
        target_scale = float(np.clip(self.scale * ratio, 0.82, 1.42))
        self.scale = 0.994 * self.scale + 0.006 * target_scale
        return True

    def calibrate(self, joints, legs_visible=True, hips_visible=True):
        # joints: list of 20 (x, y, z, conf)
        head = joints[3]
        hip = joints[0]
        sh_c = joints[2]
        sh_l = joints[4]
        sh_r = joints[8]
        ank_l = joints[14]
        ank_r = joints[18]

        # Synthesize shoulder center if not provided directly
        if (sh_c[3] < 0.25 or sh_c[2] > 10.0) and sh_l[3] >= 0.25 and sh_r[3] >= 0.25:
            sh_c = (
                (sh_l[0] + sh_r[0]) * 0.5,
                (sh_l[1] + sh_r[1]) * 0.5,
                (sh_l[2] + sh_r[2]) * 0.5,
                min(sh_l[3], sh_r[3])
            )

        # MediaPipe world landmarks are already metric (~1.0 = 1m); clamp scale to sane human bounds
        # so sideways turns / desk-framing recalibrations can never produce oversized skeletons.
        def _clamp_scale(raw_h: float, partial: bool = False) -> float:
            hi = 1.30 if partial else 1.42
            lo = 0.85 if partial else 0.82
            return float(np.clip(self.target_height_m / max(0.1, raw_h), lo, hi))

        # Tier 1: Full-body (Ankles visible & detected)
        if legs_visible and head[3] >= 0.25 and ank_l[3] >= 0.25 and ank_r[3] >= 0.25:
            ank_mid = (
                (ank_l[0] + ank_r[0]) * 0.5,
                (ank_l[1] + ank_r[1]) * 0.5,
                (ank_l[2] + ank_r[2]) * 0.5
            )
            raw_height = math.sqrt(
                (head[0] - ank_mid[0])**2 +
                (head[1] - ank_mid[1])**2 +
                (head[2] - ank_mid[2])**2
            )
            if 1.05 <= raw_height <= 2.8:
                self.scale = _clamp_scale(raw_height)
                self.origin = [hip[0], hip[1], hip[2]]
                self.is_calibrated = True
                self.calibration_tier = "full_body"
                return True

        # Tier 2: Flexible Torso (Head + Hips visible, ankles occluded/out of frame)
        if hips_visible and head[3] >= 0.25 and hip[3] >= 0.25:
            torso = math.sqrt(
                (sh_c[0] - hip[0])**2 +
                (sh_c[1] - hip[1])**2 +
                (sh_c[2] - hip[2])**2
            )
            head_to_hip = math.sqrt(
                (head[0] - hip[0])**2 +
                (head[1] - hip[1])**2 +
                (head[2] - hip[2])**2
            )
            raw_height = max(torso * 3.05, head_to_hip * 1.95)
            if 0.5 <= raw_height <= 3.0:
                self.scale = _clamp_scale(raw_height, partial=True)
                self.origin = [hip[0], hip[1], hip[2]]
                self.is_calibrated = True
                self.calibration_tier = "flexible_torso"
                return True

        # Tier 3: Upper-Body / Desk framing (Head + Shoulders visible)
        if head[3] >= 0.25 and sh_l[3] >= 0.25 and sh_r[3] >= 0.25:
            sh_w = math.sqrt(
                (sh_r[0] - sh_l[0])**2 +
                (sh_r[1] - sh_l[1])**2 +
                (sh_r[2] - sh_l[2])**2
            )
            head_to_sh = math.sqrt(
                (head[0] - sh_c[0])**2 +
                (head[1] - sh_c[1])**2 +
                (head[2] - sh_c[2])**2
            )
            raw_height = max(sh_w * 4.6, head_to_sh * 4.0)
            if 0.4 <= raw_height <= 3.2:
                self.scale = _clamp_scale(raw_height, partial=True)
                if hips_visible and hip[3] >= 0.25:
                    self.origin = [hip[0], hip[1], hip[2]]
                else:
                    self.origin = [sh_c[0], sh_c[1] + 0.45 / self.scale, sh_c[2]]
                self.is_calibrated = True
                self.calibration_tier = "upper_body"
                return True

        return False

    def transform(self, joints, stereo_depths=None, monocular_baseline_z=None):
        out = []
        hip = joints[0]
        if self.is_calibrated:
            scale = float(np.clip(self.scale, 0.82, 1.42))
            # Always anchor origin to live hip when visible (prevents stale Tier-3 origin_y drift)
            if hip[3] >= 0.25:
                origin_x, origin_y, origin_z = hip[0], hip[1], hip[2]
            else:
                origin_x, origin_y, origin_z = self.origin
        else:
            origin_x, origin_y, origin_z = hip[0], hip[1], hip[2]
            scale = float(np.clip(self.target_height_m / 1.55, 0.82, 1.42))

        hip_h = float(self.cfg.get('hip_height_m', 1.0))
        baseline_z = float(self.cfg.get('baseline_z_m', 2.0))
        depth_gain = float(self.cfg.get('depth_gain', 0.78))
        # Calmer Z gain on torso anchor joints (Spine/Shoulders/Hips) curbs monocular Z breathing
        # for pose_LocalOrientation while keeping full limb depth_gain on arms/legs for EnergyFactor.
        torso_z_joints = (1, 2, 4, 8, 12, 16)

        # Ground baseline Z to true physical stereo depth using robust torso median + slew-rate clamp
        # Prevents single-joint stereo outliers (walls/plain shirts) from causing whole-body Z jumps.
        raw_torso_z = None
        if stereo_depths:
            torso_zs = []
            upper_zs = []
            lower_zs = []
            for j_cand in (0, 1, 2, 3, 4, 8, 12, 16):
                if j_cand in stereo_depths:
                    _, _, cand_z, cand_conf = stereo_depths[j_cand]
                    if cand_conf >= 0.55 and 0.8 <= cand_z <= 4.5:
                        cz_f = float(cand_z)
                        torso_zs.append(cz_f)
                        if cand_conf >= 0.65:
                            if j_cand in (2, 4, 8):
                                upper_zs.append(cz_f)
                            elif j_cand in (0, 12, 16):
                                lower_zs.append(cz_f)
            if torso_zs:
                raw_torso_z = float(np.median(torso_zs))
                self._last_raw_torso_z = raw_torso_z
                # Clamp stereo baseline into Kinect v1's valid Just Dance play-zone [1.75m, 3.40m]:
                # Real Kinect v1 rejects/delays lobby recognition below ~1.65m, while bedrooms with
                # wide-angle PS4 Camera often measure 1.1m-1.6m physically.
                ref_z = float(np.clip(raw_torso_z, 1.75, 3.40))
                if self.stereo_baseline_z is None:
                    self.stereo_baseline_z = ref_z
                else:
                    # Smooth 4.5cm deadzone eliminates +-4cm whole-body stereo Z breathing during frozen held poses
                    # while keeping deliberate forward/backward steps responsive.
                    raw_dz = ref_z - self.stereo_baseline_z
                    if abs(raw_dz) > 0.045:
                        eff_dz = math.copysign(abs(raw_dz) - 0.045, raw_dz)
                        # Physical human walk speed clamp (~2.1 m/s at 60 FPS -> max 0.035m per frame)
                        dz = max(-0.035, min(0.035, eff_dz))
                        self.stereo_baseline_z = self.stereo_baseline_z + 0.12 * dz

                # Soft stereo forward/backward torso lean (shoulders Z minus hips Z)
                if upper_zs and lower_zs:
                    raw_lean = float(np.clip(float(np.median(upper_zs)) - float(np.median(lower_zs)), -0.22, 0.22))
                    d_lean = max(-0.025, min(0.025, raw_lean - self._stereo_lean_z_ema))
                    self._stereo_lean_z_ema = self._stereo_lean_z_ema + 0.18 * d_lean
                else:
                    self._stereo_lean_z_ema *= 0.90
        else:
            self._stereo_lean_z_ema *= 0.90

        # Soft temporal stereo Z-fusion for Elbows(5,9) & Wrists(6,10) during frontal arm thrusts:
        # requires L<->R verified stereo confidence (>=0.72), anatomical reach bounds [-0.68..+0.45m],
        # strict coherence against MediaPipe monocular Z (<=0.30m to reject wall locks),
        # and persists the learned Stereo->Mono Z bias for up to 15 frames (~0.5s) across plain shirts
        # or cadenced express wrist ticks (preventing 15 Hz streak deadlock).
        ref_torso_z = raw_torso_z if raw_torso_z is not None else self._last_raw_torso_z
        for j_limb in (5, 6, 9, 10):
            accepted = False
            rejected_outlier = False
            if stereo_depths and ref_torso_z is not None and j_limb in stereo_depths:
                _, _, lz, lconf = stereo_depths[j_limb]
                # Allow stereo arm rescue (lconf >= 0.52) when primary-eye visibility is degraded (< 0.52)
                is_rescued = joints[j_limb][3] < 0.52
                min_lconf = 0.52 if is_rescued else 0.72
                if lconf >= min_lconf and 0.6 <= lz <= 4.5:
                    rel_stereo_dz = float(lz) - ref_torso_z
                    if -0.68 <= rel_stereo_dz <= 0.45:
                        rel_mono_dz = (joints[j_limb][2] - origin_z) * scale * depth_gain
                        diff_z = rel_stereo_dz - rel_mono_dz
                        max_diff_z = 0.42 if is_rescued else 0.30
                        if abs(diff_z) <= max_diff_z:
                            accepted = True
                            self._stereo_limb_streak[j_limb] += 1
                            self._stereo_limb_hold[j_limb] = 15
                            req_streak = 1 if is_rescued else 2
                            if self._stereo_limb_streak[j_limb] >= req_streak:
                                gain_corr = 0.45
                                max_corr = 0.16
                                target_corr = float(np.clip(diff_z * gain_corr, -max_corr, max_corr))
                                prev_c = self._stereo_limb_corr[j_limb]
                                step_c = max(-0.024, min(0.024, target_corr - prev_c))
                                self._stereo_limb_corr[j_limb] = prev_c + 0.35 * step_c
                        else:
                            rejected_outlier = True
                    else:
                        rejected_outlier = True
            if not accepted:
                if rejected_outlier:
                    self._stereo_limb_streak[j_limb] = 0
                    self._stereo_limb_hold[j_limb] = 0
                    self._stereo_limb_corr[j_limb] *= 0.85
                elif self._stereo_limb_hold[j_limb] > 0:
                    self._stereo_limb_hold[j_limb] -= 1
                    self._stereo_limb_corr[j_limb] *= 0.965
                else:
                    self._stereo_limb_streak[j_limb] = 0
                    self._stereo_limb_corr[j_limb] *= 0.85

        # Persist smoothed stereo baseline even when a frame misses stereo triangulation
        # (fixes ±0.70m single-frame Z teleports back to default baseline_z_m=2.2m!)
        if self.stereo_baseline_z is not None:
            baseline_z = self.stereo_baseline_z
        elif monocular_baseline_z is not None:
            baseline_z = float(np.clip(float(monocular_baseline_z), 1.75, 3.40))

        lean_corr = self._stereo_lean_z_ema * 0.30

        # Continuous camera pitch & floor-plane leveling (aligns tilted TV/desk cameras to vFloorClipPlane +Y)
        if self.cfg.get('camera_pitch_compensation', True):
            self.observe_camera_pitch(joints, stereo_depths=stereo_depths)
        pitch_rad = self.camera_pitch_rad if self.cfg.get('camera_pitch_compensation', True) else 0.0
        apply_pitch = abs(pitch_rad) > 1e-4
        if apply_pitch:
            cos_p = math.cos(pitch_rad)
            sin_p = math.sin(pitch_rad)

        for idx, j in enumerate(joints):
            x, y, z, conf = j
            # Invert X: MediaPipe world X (positive to person's left) -> Kinect camera X (positive to sensor right)
            # Invert Y: MediaPipe Y down -> Kinect Y up + human hip height baseline
            # Relative limb Z stays coherent with MediaPipe's connected 3D skeleton anchored to
            # the robust torso stereo `baseline_z`, enhanced by soft stereo torso lean & frontal arm fusion.
            k_x = -(x - origin_x) * scale
            k_y = -(y - origin_y) * scale + hip_h
            eff_dg = (depth_gain * 0.72) if idx in torso_z_joints else depth_gain
            k_z = baseline_z + (z - origin_z) * scale * eff_dg

            if idx == 1:
                k_z += lean_corr * 0.50
            elif idx in (2, 4, 8):
                k_z += lean_corr
            elif idx in (5, 6, 9, 10):
                k_z += self._stereo_limb_corr[idx]
            elif idx == 7:
                k_z += self._stereo_limb_corr[6]
            elif idx == 11:
                k_z += self._stereo_limb_corr[10]

            # Orthonormal X-axis rotation around hip anchor (0, hip_h, baseline_z) preserves 100% of bone lengths
            if apply_pitch:
                rel_y = k_y - hip_h
                rel_z = k_z - baseline_z
                k_y = hip_h + (rel_y * cos_p + rel_z * sin_p)
                k_z = baseline_z + (-rel_y * sin_p + rel_z * cos_p)

            # ALWAYS stabilize Head(3) Z depth (both monocular AND Stereo Vision):
            # Just Dance PC sizes its built-in face-framing avatar box inversely to Head.z.
            # Unfiltered stereo disparity or monocular breathing causes constant face zoom-in/zoom-out.
            if idx == 3:
                raw_head_dz = float(np.clip((z - origin_z) * scale * (depth_gain * 0.15), -0.08, 0.08))
                target_head_z = baseline_z + raw_head_dz
                if self._head_z_ema is None:
                    self._head_z_ema = target_head_z
                else:
                    diff_h = target_head_z - self._head_z_ema
                    if abs(diff_h) > 0.025:
                        clamped_step = max(-0.015, min(0.015, diff_h))
                        self._head_z_ema = self._head_z_ema + 0.08 * clamped_step
                k_z = self._head_z_ema

            out.append((k_x, k_y, k_z, conf))
        return out


class CameraSpaceXTracker:
    """
    Tracks player horizontal movement in 2D camera normalized coordinates
    and computes the lateral offset (dx in meters) to translate the 3D skeleton.
    Uses a 1D continuous-time One-Euro filter so small stationary hip sway never injects
    spurious lateral velocity into slow hand moves, while deliberate steps across Slots 1-4 remain responsive.
    """
    REF_DT = 1.0 / 30.0

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_x = 0.0

    def reset(self):
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_x = 0.0

    def update(self, norm, dt=None, room_z_m=None):
        if not self.cfg.get('camera_x_slot_tracking', True):
            return 0.0
        try:
            # MediaPipe normalized landmarks: LEFT_HIP = 23, RIGHT_HIP = 24
            # If hips are visible and within frame, use hip center
            has_hips = (
                len(norm) > RIGHT_HIP and
                getattr(norm[LEFT_HIP], 'visibility', 1.0) >= 0.25 and
                getattr(norm[RIGHT_HIP], 'visibility', 1.0) >= 0.25
            )
            if has_hips:
                cam_x = (float(norm[LEFT_HIP].x) + float(norm[RIGHT_HIP].x)) * 0.5
            elif len(norm) > RIGHT_SHOULDER:
                # Partial-body fallback: use shoulder center
                cam_x = (float(norm[LEFT_SHOULDER].x) + float(norm[RIGHT_SHOULDER].x)) * 0.5
            else:
                return self.offset if self.valid else 0.0

            # When facing the camera: stepping to player's right moves player towards left of camera frame (cam_x < 0.5).
            # In Kinect space, positive X is to player's right.
            # So (0.5 - cam_x) yields positive offset for player's right, negative for player's left.
            if self.cfg.get('camera_x_reverse_for_coach_selection', True):
                centered = 0.5 - cam_x
            else:
                centered = cam_x - 0.5

            dz = float(self.cfg.get('camera_x_deadzone', 0.025))
            if abs(centered) < dz:
                centered = 0.0
            else:
                sign = 1.0 if centered > 0 else -1.0
                centered = (abs(centered) - dz) * sign

            # Pinhole camera room unprojection: X_m = (u - 0.5) * 2 * Z * tan(HFOV / 2)
            # Capped cleanly to Kinect v1's true play-zone span [1.80..2.75m] so wide-angle 85deg PS4 Camera
            # never over-amplifies hip sway into 5 m/s lateral whole-body jumps (preventing PERFECT_MALUS).
            if room_z_m is not None and self.cfg.get('camera_pinhole_unprojection', True):
                z_clamped = max(1.40, min(3.80, float(room_z_m)))
                default_hfov = 72.0 if str(self.cfg.get('camera_mode', '')).lower() == 'pscam' else 62.0
                hfov_deg = max(45.0, min(90.0, float(self.cfg.get('camera_hfov_deg', default_hfov))))
                span_x_m = max(1.80, min(2.75, 2.0 * z_clamped * math.tan(math.radians(hfov_deg * 0.5))))
                target = centered * span_x_m
            else:
                target = centered * float(self.cfg.get('camera_x_range_m', 2.2))

            if self.cfg.get('coach_assist_enabled', False):
                target = target * float(self.cfg.get('coach_assist_multiplier', 1.0))
            max_m = float(self.cfg.get('coach_assist_max_m', 1.20))
            target = float(np.clip(target, -max_m, max_m))

            dt_sec = min(0.10, max(0.004, float(dt))) if (dt is not None and dt > 0.0005) else self.REF_DT
            max_step = max(0.05, 0.12 * (dt_sec / self.REF_DT))

            if not self.valid:
                self.offset = target
                self._prev_target = target
                self._vel_x = 0.0
                self.valid = True
            else:
                # 1D One-Euro filter: calms small hip sway (~1.2 Hz floor) so slow hand poses stay
                # uncontaminated, while deliberate walking across dancer slots opens cutoff rapidly.
                raw_vx = (target - self._prev_target) / dt_sec
                a_d = AdaptiveSmoother._cutoff_alpha(1.2, dt_sec)
                self._vel_x = self._vel_x + a_d * (raw_vx - self._vel_x)
                self._prev_target = target

                eff_v = max(0.0, abs(self._vel_x) - 0.08)
                fc_x = 1.2 + 4.0 * eff_v
                eff_alpha = min(0.85, AdaptiveSmoother._cutoff_alpha(fc_x, dt_sec))

                # Clamp single-frame lateral offset jump (prevents whole-body ping-pong on hip/shoulder flicker)
                delta = float(np.clip(target - self.offset, -max_step, max_step))
                self.offset = self.offset + delta * eff_alpha

            return self.offset
        except Exception:
            return self.offset if self.valid else 0.0


def apply_camera_space_translation(joints, norm, tracker, cfg=None, dt=None, room_z_m=None):
    """
    Translates all 20 joints in Kinect space by the lateral camera-space offset dx.
    Preserves relative internal skeleton geometry while shifting the player horizontally.
    """
    if not joints or tracker is None:
        return joints
    dx = tracker.update(norm, dt=dt, room_z_m=room_z_m)
    if abs(dx) < 1e-5:
        return joints
    arr = np.array(joints, dtype=np.float32)
    arr[:, 0] += dx
    return [tuple(map(float, row)) for row in arr]


class CameraSpaceYTracker:
    """
    Tracks vertical whole-body dance motion (squats, crouches, knee bounces, and jumps)
    from 2D camera normalized hip coordinates scaled by live torso span.
    MediaPipe world landmarks are hip-centered (hip_y == 0), so without this tracker
    squats and jumps produce zero vertical torso/hip velocity in Kinect space.
    Maintains a slowly adapting standing baseline so desk/seated framing stays at dy = 0.
    """
    REF_DT = 1.0 / 30.0
    NOMINAL_TORSO_M = 0.50

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.base_hip_y = None
        self.base_sh_y = None
        self.base_torso_h = None
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_y = 0.0

    def reset(self):
        self.base_hip_y = None
        self.base_sh_y = None
        self.base_torso_h = None
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_y = 0.0

    def update(self, norm, dt=None, room_z_m=None, aspect_ratio=4.0 / 3.0, floor_y_norm=None):
        if not self.cfg.get('camera_y_bounce_tracking', True):
            return 0.0
        try:
            if not norm or len(norm) <= RIGHT_HIP:
                return self.offset if self.valid else 0.0

            sh_l, sh_r = norm[LEFT_SHOULDER], norm[RIGHT_SHOULDER]
            hip_l, hip_r = norm[LEFT_HIP], norm[RIGHT_HIP]
            sh_vis = min(float(getattr(sh_l, 'visibility', 1.0)), float(getattr(sh_r, 'visibility', 1.0)))
            hip_vis = min(float(getattr(hip_l, 'visibility', 1.0)), float(getattr(hip_r, 'visibility', 1.0)))

            if sh_vis < 0.30:
                # Decay gently back to 0 only when the upper body itself is lost
                self.offset *= 0.85
                return self.offset

            sh_y = 0.5 * (float(sh_l.y) + float(sh_r.y))
            hip_y = 0.5 * (float(hip_l.y) + float(hip_r.y))
            torso_h = hip_y - sh_y

            if dt is not None and dt > 0.0005:
                dt_sec = min(0.10, max(0.004, float(dt)))
            else:
                dt_sec = self.REF_DT

            if not self.valid or self.base_hip_y is None or self.base_sh_y is None or self.base_torso_h is None:
                if hip_vis < 0.30 or torso_h < 0.07:
                    return 0.0
                self.base_hip_y = hip_y
                self.base_sh_y = sh_y
                self.base_torso_h = torso_h
                self.offset = 0.0
                self._prev_target = 0.0
                self._vel_y = 0.0
                self.valid = True
                return 0.0

            # Positive dy_m = jump UP (hip_y < base_hip_y); negative dy_m = squat/kneel/floor-sit DOWN
            meters_per_norm = self.NOMINAL_TORSO_M / max(0.08, self.base_torso_h)
            if room_z_m is not None and self.cfg.get('camera_pinhole_unprojection', True):
                z_clamped = max(1.40, min(3.80, float(room_z_m)))
                default_hfov = 85.0 if str(self.cfg.get('camera_mode', '')).lower() == 'pscam' else 65.0
                hfov_deg = max(45.0, min(110.0, float(self.cfg.get('camera_hfov_deg', default_hfov))))
                ar = max(1.0, min(2.2, float(aspect_ratio or (4.0 / 3.0))))
                pinhole_y_span = (2.0 * z_clamped * math.tan(math.radians(hfov_deg * 0.5))) / ar
                # Blend 50/50 with torso-scale so vertical jumps/squats stay 1:1 even when stepping closer/farther
                meters_per_norm = 0.50 * meters_per_norm + 0.50 * pinhole_y_span

            # Floor-Plane Lock: detect true ankle takeoff above the learned room floor plane
            # so jumps reach full athletic height (+0.48m) without baseline drift, and squats/bounces
            # stay anchored cleanly when feet remain planted on the floor.
            floor_lock_on = bool(self.cfg.get('floor_plane_lock_enabled', True))
            ankle_lift_m = 0.0
            is_airborne = False
            feet_planted = False
            if floor_lock_on and floor_y_norm is not None and len(norm) > RIGHT_ANKLE:
                ank_l, ank_r = norm[LEFT_ANKLE], norm[RIGHT_ANKLE]
                ank_vis = min(
                    float(getattr(ank_l, 'visibility', 1.0)),
                    float(getattr(ank_r, 'visibility', 1.0)),
                )
                if ank_vis >= 0.45:
                    ank_l_y = float(ank_l.y)
                    ank_r_y = float(ank_r.y)
                    lowest_foot_y = max(ank_l_y, ank_r_y)
                    mid_foot_y = 0.5 * (ank_l_y + ank_r_y)
                    lift_norm = float(floor_y_norm) - lowest_foot_y
                    if lift_norm > 0.0:
                        ankle_lift_m = lift_norm * meters_per_norm
                        if ankle_lift_m > 0.045:
                            is_airborne = True
                    if abs(mid_foot_y - float(floor_y_norm)) <= 0.035 and abs(ank_l_y - ank_r_y) <= 0.05:
                        feet_planted = True

            if hip_vis >= 0.30 and torso_h >= 0.07:
                raw_dy = (self.base_hip_y - hip_y) * meters_per_norm
                if is_airborne:
                    # Fuse hip elevation with confirmed ankle takeoff above the floor plane
                    fused_jump = 0.65 * raw_dy + 0.35 * ankle_lift_m
                    raw_dy = max(raw_dy, fused_jump)
                else:
                    # Slowly adapt standing baseline only when near neutral upright stance
                    # (never adapt while airborne or mid-bounce!)
                    adapt_band = 0.07 if feet_planted else 0.11
                    if abs(raw_dy) < adapt_band:
                        base_alpha = AdaptiveSmoother._dt_adjusted_alpha(0.015, dt_sec)
                        self.base_hip_y = (1.0 - base_alpha) * self.base_hip_y + base_alpha * hip_y
                        self.base_sh_y = (1.0 - base_alpha) * self.base_sh_y + base_alpha * sh_y
                        self.base_torso_h = (1.0 - base_alpha) * self.base_torso_h + base_alpha * torso_h
            else:
                # Floor / seated / deep-lean fallback: when hips are occluded by arms/legs or near the
                # bottom frame edge (e.g. Bloody Mary floor routine), track true drop via shoulders
                # instead of floating the skeleton back to standing height!
                raw_dy = (self.base_sh_y - sh_y) * meters_per_norm

            deadzone = float(self.cfg.get('camera_y_deadzone_m', 0.025))
            if abs(raw_dy) <= deadzone:
                target = 0.0
            else:
                sign = 1.0 if raw_dy > 0.0 else -1.0
                target = sign * (abs(raw_dy) - deadzone)

            # Allow full floor-seated / kneeling routines (-0.82m) and athletic jumps (+0.48m when airborne)
            min_dy = float(self.cfg.get('camera_y_min_m', -0.82))
            default_max_dy = 0.48 if is_airborne else 0.32
            max_dy = float(self.cfg.get('camera_y_max_m', default_max_dy))
            if is_airborne and 'camera_y_max_m' not in self.cfg:
                max_dy = 0.48
            target = float(np.clip(target, min_dy, max_dy))

            # 1D One-Euro filter: suppresses tiny 2D hip-pixel micro-bobbing during slow hand moves
            # while snapping promptly on real squats, bounces, and airborne jumps.
            raw_vy = (target - self._prev_target) / dt_sec
            a_d = AdaptiveSmoother._cutoff_alpha(1.2, dt_sec)
            self._vel_y = self._vel_y + a_d * (raw_vy - self._vel_y)
            self._prev_target = target

            eff_v = max(0.0, abs(self._vel_y) - 0.08)
            fc_y = 1.2 + 5.5 * eff_v + max(0.0, abs(raw_vy) - 0.8) * 3.0
            if is_airborne:
                fc_y = max(fc_y, 7.5)
            cap_alpha = 0.92 if is_airborne else 0.85
            eff_alpha = min(cap_alpha, AdaptiveSmoother._cutoff_alpha(fc_y, dt_sec))
            step_base = 0.22 if is_airborne else 0.14
            max_step = max(0.05, step_base * (dt_sec / self.REF_DT))
            delta = float(np.clip(target - self.offset, -max_step, max_step))
            self.offset = self.offset + delta * eff_alpha
            return self.offset
        except Exception:
            return self.offset if self.valid else 0.0


def apply_camera_space_y_translation(
    joints, norm, tracker, cfg=None, dt=None, room_z_m=None, aspect_ratio=4.0 / 3.0, floor_y_norm=None
):
    """
    Translates all 20 joints vertically in Kinect space by the live squat/bounce/jump offset dy.
    Preserves internal skeleton geometry while giving Just Dance true vertical body velocity.
    """
    if not joints or tracker is None:
        return joints
    dy = tracker.update(norm, dt=dt, room_z_m=room_z_m, aspect_ratio=aspect_ratio, floor_y_norm=floor_y_norm)
    if abs(dy) < 1e-5:
        return joints
    arr = np.array(joints, dtype=np.float32)
    arr[:, 1] += dy
    return [tuple(map(float, row)) for row in arr]


def apply_slot_snap(joints, cfg=None):
    """
    Make HipCenter X more decisive for Legacy's coach-slot assignment using a C0-continuous
    piecewise linear curve (zero discontinuity across the deadzone boundary).

    Keeps full-body relative pose intact and shifts the whole skeleton together,
    so scoring geometry remains unchanged while player selection becomes less
    ambiguous near slot boundaries.
    """
    if cfg is None or not cfg.get('slot_snap_enabled', False):
        return joints
    if not joints:
        return joints
    arr = np.array(joints, dtype=np.float32)
    hip_x = float(arr[0, 0])
    gain = float(cfg.get('slot_snap_gain', 1.0))
    dead = float(cfg.get('slot_snap_deadzone', 0.06))
    if abs(hip_x) <= dead:
        target_x = hip_x
    else:
        sign = 1.0 if hip_x >= 0.0 else -1.0
        target_x = sign * (dead + (abs(hip_x) - dead) * gain)
    dx = target_x - hip_x
    arr[:, 0] += dx
    return [tuple(map(float, row)) for row in arr]


class FaceFollowPTZ:
    """
    Software Pan-Tilt-Zoom (PTZ) auto-framing & Frustum-Aligned Face/Body Follower.
    Smoothly tracks the player's face and full-body envelope, featuring:
      - 360-degree spin fallback (`face_follow_spin_fallback`): extrapolates head position
        from the torso vector (HipCenter -> ShoulderCenter) when face landmarks are occluded.
      - Dynamic Adaptive Full-Body Zoom (`face_follow_adaptive_zoom`): automatically widens
        the framing toward 1.0x when arms/legs stretch near crop edges so the 320x240
        silhouette mask is never clipped, returning to `face_follow_zoom` on standard stances.
      - Center stability deadzone to prevent micro-bobbing jitter.
    """
    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.cx = 0.5
        self.cy = 0.38
        self.target_u = 0.5
        self.target_v = 0.25
        self.current_zoom = float(self.cfg.get('face_follow_zoom', 1.22))
        self._zoom_hold_frames = 0
        self.valid = False

    def reset(self):
        self.cx = 0.5
        self.cy = 0.38
        self.target_u = 0.5
        self.target_v = 0.25
        self.current_zoom = float(self.cfg.get('face_follow_zoom', 1.22))
        self._zoom_hold_frames = 0
        self.valid = False

    def update_from_norm(self, norm_landmarks, mirrored=True, kinect_joints=None):
        if not norm_landmarks:
            return
        candidates = []
        for idx in (NOSE, LEFT_EAR, RIGHT_EAR):
            if idx < len(norm_landmarks):
                lm = norm_landmarks[idx]
                vis = float(getattr(lm, 'visibility', 1.0))
                pres = float(getattr(lm, 'presence', 1.0))
                if min(vis, pres) >= 0.18:
                    x = 1.0 - float(lm.x) if mirrored else float(lm.x)
                    y = float(lm.y)
                    candidates.append((x, y))

        # 360-degree Spin Anatomical Fallback: when player turns their back to the camera
        # and face landmarks drop below visibility, extrapolate head above ShoulderCenter
        if not candidates and bool(self.cfg.get('face_follow_spin_fallback', True)):
            if len(norm_landmarks) > RIGHT_SHOULDER:
                sh_l = norm_landmarks[LEFT_SHOULDER]
                sh_r = norm_landmarks[RIGHT_SHOULDER]
                vis_l = min(float(getattr(sh_l, 'visibility', 1.0)), float(getattr(sh_l, 'presence', 1.0)))
                vis_r = min(float(getattr(sh_r, 'visibility', 1.0)), float(getattr(sh_r, 'presence', 1.0)))
                if min(vis_l, vis_r) >= 0.15:
                    lx = 1.0 - float(sh_l.x) if mirrored else float(sh_l.x)
                    rx = 1.0 - float(sh_r.x) if mirrored else float(sh_r.x)
                    ly, ry = float(sh_l.y), float(sh_r.y)
                    sh_cx = (lx + rx) * 0.5
                    sh_cy = (ly + ry) * 0.5
                    sh_w = max(0.08, math.hypot(rx - lx, ry - ly))

                    # Use torso vector (Hip -> Shoulder) if hips are visible, else vertical offset
                    if len(norm_landmarks) > RIGHT_HIP:
                        hl = norm_landmarks[LEFT_HIP]
                        hr = norm_landmarks[RIGHT_HIP]
                        if min(float(getattr(hl, 'visibility', 1.0)), float(getattr(hr, 'visibility', 1.0))) >= 0.20:
                            hx = ((1.0 - float(hl.x) if mirrored else float(hl.x)) + (1.0 - float(hr.x) if mirrored else float(hr.x))) * 0.5
                            hy = (float(hl.y) + float(hr.y)) * 0.5
                            vx = sh_cx - hx
                            vy = sh_cy - hy
                            candidates.append((sh_cx + vx * 0.42, sh_cy + vy * 0.42))
                    if not candidates:
                        candidates.append((sh_cx, max(0.05, sh_cy - sh_w * 0.55)))

        if candidates:
            tx = sum(c[0] for c in candidates) / len(candidates)
            ty = sum(c[1] for c in candidates) / len(candidates)
            # Apply slight vertical bias so head & hair are comfortably framed in avatar box
            ty += float(self.cfg.get('face_follow_y_bias', 0.06))
            tx = float(np.clip(tx, 0.0, 1.0))
            ty = float(np.clip(ty, 0.0, 1.0))
            a = float(np.clip(float(self.cfg.get('face_follow_smoothing', 0.20)), 0.02, 1.0))
            if not self.valid:
                self.cx = tx
                self.cy = ty
                self.current_zoom = max(1.0, float(self.cfg.get('face_follow_zoom', 1.22)))
                self.valid = True
            else:
                # Apply soft central deadzone to suppress micro-bobbing jitter while dancing
                deadzone = float(self.cfg.get('face_follow_deadzone', 0.018))
                disp = math.hypot(tx - self.cx, ty - self.cy)
                eff_a = a * 0.20 if disp < deadzone else a
                self.cx = self.cx * (1.0 - eff_a) + tx * eff_a
                self.cy = self.cy * (1.0 - eff_a) + ty * eff_a

        # Dynamic Adaptive Full-Body Zoom (opt-in; disabled by default to keep framing rock-steady)
        # Uses strict in-frame high-confidence landmarks + hysteresis + hold timer so seated/occluded
        # limbs never cause zoom-in/zoom-out pumping.
        base_zoom = max(1.0, float(self.cfg.get('face_follow_zoom', 1.22)))
        if bool(self.cfg.get('face_follow_adaptive_zoom', False)) and base_zoom > 1.01:
            xs, ys = [], []
            for idx in (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE):
                if idx < len(norm_landmarks):
                    lm = norm_landmarks[idx]
                    if min(float(getattr(lm, 'visibility', 1.0)), float(getattr(lm, 'presence', 1.0))) >= 0.55:
                        lx = 1.0 - float(lm.x) if mirrored else float(lm.x)
                        ly = float(lm.y)
                        if 0.0 <= lx <= 1.0 and 0.0 <= ly <= 1.0:
                            xs.append(lx)
                            ys.append(ly)
            if len(xs) >= 3:
                span_x = (max(xs) - min(xs)) + 0.18  # safety breathing margin
                span_y = (max(ys) - min(ys)) + 0.16
                max_span = max(span_x, span_y)
                if max_span > (1.0 / base_zoom):
                    desired_zoom = float(np.clip(1.0 / max(0.5, max_span), 1.0, base_zoom))
                else:
                    desired_zoom = base_zoom

                zoom_diff = desired_zoom - self.current_zoom
                if zoom_diff < -0.025:
                    # Widen promptly when limbs genuinely approach frame edges, and hold
                    self.current_zoom = 0.86 * self.current_zoom + 0.14 * desired_zoom
                    self._zoom_hold_frames = 35
                elif zoom_diff > 0.040:
                    # Return very slowly only after hold cooldown expires (prevents pumping)
                    if self._zoom_hold_frames > 0:
                        self._zoom_hold_frames -= 1
                    else:
                        self.current_zoom = 0.97 * self.current_zoom + 0.03 * desired_zoom
                elif self._zoom_hold_frames > 0:
                    self._zoom_hold_frames -= 1
            else:
                if self._zoom_hold_frames > 0:
                    self._zoom_hold_frames -= 1
                elif abs(base_zoom - self.current_zoom) > 0.040:
                    self.current_zoom = 0.97 * self.current_zoom + 0.03 * base_zoom
        else:
            self.current_zoom = base_zoom

        # Compute exact 2D frustum UV coordinate where Just Dance PC samples the 3D Head(3) joint
        # NuiTransformSkeletonToDepthImage (320x240):
        #   u = 0.5 + (285.63 / 320.0) * (X / Z)
        #   v = 0.5 - (285.63 / 240.0) * (Y_frustum / Z)
        # Just Dance Legacy lowers skeleton Y by the adaptive floor offset (~0.97m) so Head Y_frustum ~ 0.565m.
        if kinect_joints and len(kinect_joints) > 3:
            hx, hy, hz, _ = kinect_joints[3]
            hip_y = float(kinect_joints[0][1])
            z_safe = max(0.8, float(hz))
            # Relative head height above hip in calibrated skeleton (~0.56m..0.72m),
            # matching Just Dance Legacy's internal floor-relative frustum projection
            y_frustum = max(0.15, min(0.75, float(hy) - max(0.0, hip_y - 0.05)))
            tu = 0.5 + (285.63 / 320.0) * (float(hx) / z_safe)
            tv = 0.5 - (285.63 / 240.0) * (y_frustum / z_safe)
            tu = float(np.clip(tu, 0.15, 0.85))
            tv = float(np.clip(tv, 0.14, 0.65))
            deadzone = float(self.cfg.get('face_follow_deadzone', 0.018))
            a_t = float(np.clip(float(self.cfg.get('face_follow_smoothing', 0.20)), 0.05, 1.0))
            disp_t = math.hypot(tu - self.target_u, tv - self.target_v)
            eff_at = a_t * 0.15 if disp_t < deadzone else a_t
            self.target_u = self.target_u * (1.0 - eff_at) + tu * eff_at
            self.target_v = self.target_v * (1.0 - eff_at) + tv * eff_at
        else:
            self.target_u = 0.5
            self.target_v = 0.25

    def apply(self, frame, mask=None):
        if not self.cfg.get('face_follow_enabled', True):
            return frame, mask
        if not self.valid or frame is None:
            return frame, mask
        h, w = frame.shape[:2]
        zoom = max(1.0, float(self.current_zoom))

        # Place detected face (self.cx, self.cy) at the exact frustum UV (self.target_u, self.target_v)
        # where Just Dance PC crops the player avatar square ("quadradinho").
        # Using warpAffine with BORDER_REPLICATE guarantees exact alignment even near frame edges.
        M = np.array([
            [zoom, 0.0, (self.target_u - zoom * self.cx) * w],
            [0.0, zoom, (self.target_v - zoom * self.cy) * h],
        ], dtype=np.float32)
        out_frame = cv2.warpAffine(
            frame, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        out_mask = None
        if mask is not None:
            mh, mw = mask.shape[:2]
            M_mask = np.array([
                [zoom, 0.0, (self.target_u - zoom * self.cx) * mw],
                [0.0, zoom, (self.target_v - zoom * self.cy) * mh],
            ], dtype=np.float32)
            out_mask = cv2.warpAffine(
                mask, M_mask, (mw, mh),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
        return out_frame, out_mask
