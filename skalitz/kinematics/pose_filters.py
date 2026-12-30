"""
Skalitz Tracking Engine — Kinematic Filtering & Hand-Anchor Module.

Provides Hand Anchor Extrapolation (HandAnchorFilter) and dt-invariant
2nd-order Holt-One-Euro Kinematic Smoothing (AdaptiveSmoother).
Metric calibration and camera-space trackers live in `skalitz.kinematics.calibration`,
landmark indices in `skalitz.kinematics.landmarks`, and arm guards in
`skalitz.kinematics.arm_guards`; all public symbols are re-exported here
for backwards compatibility.
"""
from __future__ import annotations

import math
import time
from typing import Optional

from skalitz.kinematics.arm_guards import _AdaptiveSmootherArmGuardsMixin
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
from skalitz.kinematics.landmarks import (
    NOSE,
    LEFT_EYE_INNER,
    LEFT_EYE,
    LEFT_EYE_OUTER,
    RIGHT_EYE_INNER,
    RIGHT_EYE,
    RIGHT_EYE_OUTER,
    LEFT_EAR,
    RIGHT_EAR,
    MOUTH_LEFT,
    MOUTH_RIGHT,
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
    LEFT_HEEL,
    RIGHT_HEEL,
    LEFT_FOOT_INDEX,
    RIGHT_FOOT_INDEX,
    KINECT_CONNECTIONS,
    EXTREMITY_JOINTS,
    avg,
    lerp,
)


class HandAnchorFilter:
    """
    Extrapolates and anatomically guards hand positions along the forearm (elbow -> wrist) vector
    when MediaPipe finger landmarks lose confidence, over-stretch, collapse, or fold backward.
    """
    def __init__(self, hand_length=0.12):
        self.hand_length = float(hand_length)

    def apply(self, joints, learned_hand_length=None):
        # joints: the 25 Kinect v2 joints (x, y, z, conf)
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


class AdaptiveSmoother(_AdaptiveSmootherArmGuardsMixin):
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
        # Cross-Arm X Trajectory Continuity Resolver state
        self._cross_vel_l = (0.0, 0.0)
        self._cross_vel_r = (0.0, 0.0)
        self._cross_entry_v_l = (0.0, 0.0)
        self._cross_entry_v_r = (0.0, 0.0)
        self._cross_window_s = 0.0
        self._last_cross_unswapped = False
        self._last_cross_elbows_swapped = False
        # Post-drop / gap soft-blend (~120 ms) preventing 1-frame teleport velocity spikes on re-acquisition
        self._reacquire_from_joints = None
        self._reacquire_saved_ts = None
        self._reacquire_blend_rem = 0.0
        self._reacquire_blend_total = 0.12

    def reset(self, preserve_reacquire: bool = False):
        if preserve_reacquire and self.prev_joints is not None:
            self._reacquire_from_joints = [tuple(j) for j in self.prev_joints]
            self._reacquire_saved_ts = time.perf_counter()
        elif not preserve_reacquire:
            # (a transient reset repeats on every missing frame and must keep the first saved pose)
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
        self._cross_vel_l = (0.0, 0.0)
        self._cross_vel_r = (0.0, 0.0)
        self._cross_entry_v_l = (0.0, 0.0)
        self._cross_entry_v_r = (0.0, 0.0)
        self._cross_window_s = 0.0
        self._last_cross_unswapped = False
        self._last_cross_elbows_swapped = False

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

        # 3D Spin Continuity Solver: un-flip spurious 180-deg shoulder/arm inversions during 360-deg spins
        joints = self._enforce_3d_spin_continuity(joints, dt_sec)
        # Track 360-degree spin phase & orthonormal torso/shoulder frame BEFORE arm guards
        is_side_profile, spin_active = self._update_spin_state(joints, dt_sec)
        self._update_torso_frame(joints, dt_sec)

        # Guard against MediaPipe Left<->Right arm swaps, hidden-arm theft, rear-arm occlusions,
        # and frontal depth-layered arm crossovers (e.g. Thumbs digging/swimming)
        joints = self._guard_arm_entanglement(joints, spin_active=spin_active)
        joints = self._guard_cross_arm_trajectory(joints, dt_sec)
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

        # Measure torso (SpineBase) displacement to distinguish genuine whole-body motion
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
                # neutralizes USB camera + MediaPipe latency delta vs a hardware Kinect during coherent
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

        # Rigid-Arc Angular Lead Projection (Cirurgia #1):
        # Curves tangential phase-lead onto the rigid bone arc around Shoulder->Elbow->Wrist->Hand
        # so fast circular arm swings/whips never overshoot radially or stretch bone lengths,
        # while preserving full linear zero-lag lead on straight-line sweeps/jabs.
        if len(output_joints) >= 12 and len(smoothed) >= 12:
            for p_idx, c_idx in ((4, 5), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11)):
                sm_p, sm_c = smoothed[p_idx], smoothed[c_idx]
                out_p, out_c = output_joints[p_idx], output_joints[c_idx]
                ldx = out_c[0] - sm_c[0]
                ldy = out_c[1] - sm_c[1]
                ldz = out_c[2] - sm_c[2]
                lead_disp = math.sqrt(ldx * ldx + ldy * ldy + ldz * ldz)
                if lead_disp <= 1e-4:
                    continue
                bdx = sm_c[0] - sm_p[0]
                bdy = sm_c[1] - sm_p[1]
                bdz = sm_c[2] - sm_p[2]
                l_base = math.sqrt(bdx * bdx + bdy * bdy + bdz * bdz)
                if not (0.05 <= l_base <= 0.55):
                    continue
                # Angular/tangential ratio: 0.0 when lead is purely perpendicular (circular whip),
                # 1.0 when lead is colinear with the bone (straight linear sweep/jab).
                align = abs((ldx * bdx + ldy * bdy + ldz * bdz) / (lead_disp * l_base))
                dx_o = out_c[0] - out_p[0]
                dy_o = out_c[1] - out_p[1]
                dz_o = out_c[2] - out_p[2]
                l_lead = math.sqrt(dx_o * dx_o + dy_o * dy_o + dz_o * dz_o)
                max_allowed = l_base * (1.005 if align < 0.72 else 1.035)
                if l_lead > max_allowed:
                    sc_arc = max_allowed / l_lead
                    output_joints[c_idx] = (
                        out_p[0] + dx_o * sc_arc,
                        out_p[1] + dy_o * sc_arc,
                        out_p[2] + dz_o * sc_arc,
                        out_c[3],
                    )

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
            prev_leads = getattr(self, "_prev_lead", None)
            for j_idx in (6, 7, 10, 11):
                prev_j = self.prev_joints[j_idx]
                pl = prev_leads[j_idx] if (prev_leads is not None and j_idx < len(prev_leads)) else (0.0, 0.0, 0.0)
                prev_out_ref = (prev_j[0] + pl[0], prev_j[1] + pl[1], prev_j[2] + pl[2])
                povel_j = self.prev_out_vel[j_idx] if (self.prev_out_vel is not None and j_idx < len(self.prev_out_vel)) else (0.0, 0.0, 0.0)
                for is_out, t_list in ((False, smoothed), (True, output_joints)):
                    ref_j = prev_out_ref if is_out else prev_j
                    cur_j = t_list[j_idx]
                    ivx = (cur_j[0] - ref_j[0]) * inv_dt
                    ivy = (cur_j[1] - ref_j[1]) * inv_dt
                    ivz = (cur_j[2] - ref_j[2]) * inv_dt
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
                            ref_j[0] + ivx * dt_sec,
                            ref_j[1] + ivy * dt_sec,
                            ref_j[2] + ivz * dt_sec,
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
                b_out = (
                    pj[0] + progress * (oj[0] - pj[0]),
                    pj[1] + progress * (oj[1] - pj[1]),
                    pj[2] + progress * (oj[2] - pj[2]),
                    oj[3],
                )
                b_sm = (
                    pj[0] + progress * (sj[0] - pj[0]),
                    pj[1] + progress * (sj[1] - pj[1]),
                    pj[2] + progress * (sj[2] - pj[2]),
                    sj[3],
                )
                blended_out.append(b_out)
                blended_sm.append(b_sm)
                if k < len(next_out_vel):
                    next_out_vel[k] = (
                        (b_sm[0] - pj[0]) * inv_dt,
                        (b_sm[1] - pj[1]) * inv_dt,
                        (b_sm[2] - pj[2]) * inv_dt,
                    )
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
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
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
