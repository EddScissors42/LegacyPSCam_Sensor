"""
Skalitz Tracking Engine — Metric Calibration, Camera-Space & PTZ Module.

Provides Multi-Tier Skeleton Height Calibration (SkeletonCalibrator),
continuous-time lateral/vertical Camera-Space Trackers (CameraSpaceXTracker,
CameraSpaceYTracker), Coach Slot Snap, and Software FaceFollowPTZ framing.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

# MediaPipe 33 Landmark Constants needed by calibration & camera-space trackers
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

_REF_DT_30HZ = 1.0 / 30.0


def cutoff_alpha(cutoff_hz: float, dt_sec: float) -> float:
    """Exact continuous-time low-pass smoothing factor: 1 - exp(-2 * pi * fc * dt)."""
    fc = max(0.05, float(cutoff_hz))
    return 1.0 - math.exp(-2.0 * math.pi * fc * dt_sec)


def dt_adjusted_alpha(alpha_at_ref: float, dt_sec: float, ref_dt: float = _REF_DT_30HZ) -> float:
    """
    Converts a reference-tick (30 Hz) EMA smoothing factor into the mathematically
    equivalent continuous-time factor for step size `dt_sec`:
        eff_alpha = 1 - (1 - alpha_ref) ** (dt_sec / ref_dt)
    """
    a = min(0.99, max(0.0, float(alpha_at_ref)))
    if abs(dt_sec - ref_dt) < 1e-6:
        return a
    return 1.0 - (1.0 - a) ** (dt_sec / ref_dt)


class SkeletonCalibrator:
    """
    Calibrates skeleton height and coordinate frame to match Just Dance Kinect expectations.
    - MediaPipe Y is positive downwards -> Inverted to positive upwards.
    - Hip Center is mapped to Y = hip_height_m (default 1.0m).
    - Depth baseline is placed at baseline_z_m (default 2.0m / 2.2m from config).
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
        self._pitch_seeded_from_room = False
        self._pitch_drift_streak = 0
        self._seed_room_pitch()

    def _seed_room_pitch(self) -> None:
        if not bool(self.cfg.get("room_memory_enabled", True)):
            return
        cache = self.cfg.get("room_calibration_cache")
        if not isinstance(cache, dict) or not cache:
            return
        rk = self.cfg.get("_room_key")
        if not rk:
            cmode = str(self.cfg.get("camera_mode", "")).strip().lower()
            cidx = self.cfg.get("camera_index", 0)
            if cmode:
                rk = f"{cmode}:{cidx}"
        entry = cache.get(rk) if rk else None
        if isinstance(entry, dict) and "pitch_deg" in entry:
            try:
                p_deg = float(entry["pitch_deg"])
                if math.isfinite(p_deg) and -25.0 <= p_deg <= 25.0:
                    self.camera_pitch_rad = max(-0.384, min(0.384, math.radians(p_deg)))
                    self._pitch_seeded_from_room = True
                    self._pitch_drift_streak = 0
            except (TypeError, ValueError):
                pass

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
        self._pitch_seeded_from_room = False
        self._pitch_drift_streak = 0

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

        # Auto-invalidate seeded room pitch if the physical camera was moved (> 4 deg for 10 clean frames)
        if self._pitch_seeded_from_room:
            if abs(clamped_pitch - self.camera_pitch_rad) > math.radians(4.0):
                self._pitch_drift_streak += 1
                if self._pitch_drift_streak >= 10:
                    self._pitch_seeded_from_room = False
                    self._pitch_drift_streak = 0
                    self._pitch_samples = [clamped_pitch]
                    self.camera_pitch_rad = clamped_pitch
                    return True
            else:
                self._pitch_drift_streak = 0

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

        if (sh_c[3] < 0.25 or sh_c[2] > 10.0) and sh_l[3] >= 0.25 and sh_r[3] >= 0.25:
            sh_c = (
                (sh_l[0] + sh_r[0]) * 0.5,
                (sh_l[1] + sh_r[1]) * 0.5,
                (sh_l[2] + sh_r[2]) * 0.5,
                min(sh_l[3], sh_r[3])
            )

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
        torso_z_joints = (1, 2, 4, 8, 12, 16)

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
                ref_z = float(np.clip(raw_torso_z, 1.75, 3.40))
                if self.stereo_baseline_z is None:
                    self.stereo_baseline_z = ref_z
                else:
                    raw_dz = ref_z - self.stereo_baseline_z
                    if abs(raw_dz) > 0.045:
                        eff_dz = math.copysign(abs(raw_dz) - 0.045, raw_dz)
                        dz = max(-0.035, min(0.035, eff_dz))
                        self.stereo_baseline_z = self.stereo_baseline_z + 0.12 * dz

                if upper_zs and lower_zs:
                    raw_lean = float(np.clip(float(np.median(upper_zs)) - float(np.median(lower_zs)), -0.22, 0.22))
                    d_lean = max(-0.025, min(0.025, raw_lean - self._stereo_lean_z_ema))
                    self._stereo_lean_z_ema = self._stereo_lean_z_ema + 0.18 * d_lean
                else:
                    self._stereo_lean_z_ema *= 0.90
        else:
            self._stereo_lean_z_ema *= 0.90

        ref_torso_z = raw_torso_z if raw_torso_z is not None else self._last_raw_torso_z
        for j_limb in (5, 6, 9, 10):
            accepted = False
            rejected_outlier = False
            if stereo_depths and ref_torso_z is not None and j_limb in stereo_depths:
                _, _, lz, lconf = stereo_depths[j_limb]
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
                prev_c = self._stereo_limb_corr[j_limb]
                if rejected_outlier:
                    self._stereo_limb_streak[j_limb] = 0
                    self._stereo_limb_hold[j_limb] = 0
                    decay_c = prev_c * 0.85
                    self._stereo_limb_corr[j_limb] = prev_c + max(-0.012, min(0.012, decay_c - prev_c))
                elif self._stereo_limb_hold[j_limb] > 0:
                    self._stereo_limb_hold[j_limb] -= 1
                    decay_c = prev_c * 0.965
                    self._stereo_limb_corr[j_limb] = prev_c + max(-0.012, min(0.012, decay_c - prev_c))
                else:
                    self._stereo_limb_streak[j_limb] = 0
                    decay_c = prev_c * 0.85
                    self._stereo_limb_corr[j_limb] = prev_c + max(-0.012, min(0.012, decay_c - prev_c))

        if self.stereo_baseline_z is not None:
            baseline_z = self.stereo_baseline_z
        elif monocular_baseline_z is not None:
            baseline_z = float(np.clip(float(monocular_baseline_z), 1.75, 3.40))

        lean_corr = self._stereo_lean_z_ema * 0.30

        if self.cfg.get('camera_pitch_compensation', True):
            self.observe_camera_pitch(joints, stereo_depths=stereo_depths)
        pitch_rad = self.camera_pitch_rad if self.cfg.get('camera_pitch_compensation', True) else 0.0
        apply_pitch = abs(pitch_rad) > 1e-4
        if apply_pitch:
            cos_p = math.cos(pitch_rad)
            sin_p = math.sin(pitch_rad)

        for idx, j in enumerate(joints):
            x, y, z, conf = j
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

            if apply_pitch:
                rel_y = k_y - hip_h
                rel_z = k_z - baseline_z
                k_y = hip_h + (rel_y * cos_p + rel_z * sin_p)
                k_z = baseline_z + (-rel_y * sin_p + rel_z * cos_p)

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
            has_hips = (
                len(norm) > RIGHT_HIP and
                getattr(norm[LEFT_HIP], 'visibility', 1.0) >= 0.25 and
                getattr(norm[RIGHT_HIP], 'visibility', 1.0) >= 0.25
            )
            if has_hips:
                cam_x = (float(norm[LEFT_HIP].x) + float(norm[RIGHT_HIP].x)) * 0.5
            elif len(norm) > RIGHT_SHOULDER:
                cam_x = (float(norm[LEFT_SHOULDER].x) + float(norm[RIGHT_SHOULDER].x)) * 0.5
            else:
                return self.offset if self.valid else 0.0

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

            if room_z_m is not None and self.cfg.get('camera_pinhole_unprojection', True):
                z_clamped = max(1.40, min(3.80, float(room_z_m)))
                default_hfov = 73.0 if str(self.cfg.get('camera_mode', '')).lower() == 'pscam' else 62.0
                hfov_deg = max(45.0, min(90.0, float(self.cfg.get('camera_hfov_deg', default_hfov))))
                span_x_m = max(1.80, min(2.75, 2.0 * z_clamped * math.tan(math.radians(hfov_deg * 0.5))))
                target = centered * span_x_m
            else:
                target = centered * float(self.cfg.get('camera_x_range_m', 2.2))

            if self.cfg.get('coach_assist_enabled', False):
                target = target * float(self.cfg.get('coach_assist_multiplier', 1.0))
            max_m = float(self.cfg.get('coach_assist_max_m', 1.20))
            target = max(-max_m, min(max_m, float(target)))

            dt_sec = min(0.10, max(0.004, float(dt))) if (dt is not None and dt > 0.0005) else self.REF_DT
            max_step = max(0.05, 0.12 * (dt_sec / self.REF_DT))

            if not self.valid:
                self.offset = target
                self._prev_target = target
                self._vel_x = 0.0
                self.valid = True
            else:
                raw_vx = (target - self._prev_target) / dt_sec
                a_d = cutoff_alpha(1.2, dt_sec)
                self._vel_x = self._vel_x + a_d * (raw_vx - self._vel_x)
                self._prev_target = target

                eff_v = max(0.0, abs(self._vel_x) - 0.08)
                fc_x = 1.2 + 4.0 * eff_v
                eff_alpha = min(0.85, cutoff_alpha(fc_x, dt_sec))

                delta = max(-max_step, min(max_step, target - self.offset))
                self.offset = self.offset + delta * eff_alpha

            return self.offset
        except Exception:
            return self.offset if self.valid else 0.0


def apply_camera_space_translation(joints, norm, tracker, cfg=None, dt=None, room_z_m=None):
    """
    Translates all 20 joints in Kinect space by the lateral camera-space offset dx
    using a zero-NumPy scalar list comprehension (preserves full float64 precision).
    """
    if not joints or tracker is None:
        return joints
    dx = float(tracker.update(norm, dt=dt, room_z_m=room_z_m))
    if abs(dx) < 1e-5:
        return joints
    return [(float(j[0]) + dx, float(j[1]), float(j[2]), float(j[3])) for j in joints]


class CameraSpaceYTracker:
    """
    Tracks vertical whole-body dance motion (squats, crouches, knee bounces, and jumps)
    from 2D camera normalized hip coordinates scaled by live torso span.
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

            meters_per_norm = self.NOMINAL_TORSO_M / max(0.08, self.base_torso_h)
            if room_z_m is not None and self.cfg.get('camera_pinhole_unprojection', True):
                z_clamped = max(1.40, min(3.80, float(room_z_m)))
                default_hfov = 73.0 if str(self.cfg.get('camera_mode', '')).lower() == 'pscam' else 62.0
                hfov_deg = max(45.0, min(110.0, float(self.cfg.get('camera_hfov_deg', default_hfov))))
                ar = max(1.0, min(2.2, float(aspect_ratio or (4.0 / 3.0))))
                pinhole_y_span = (2.0 * z_clamped * math.tan(math.radians(hfov_deg * 0.5))) / ar
                meters_per_norm = 0.50 * meters_per_norm + 0.50 * pinhole_y_span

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
                    fused_jump = 0.65 * raw_dy + 0.35 * ankle_lift_m
                    raw_dy = max(raw_dy, fused_jump)
                else:
                    adapt_band = 0.07 if feet_planted else 0.11
                    if abs(raw_dy) < adapt_band:
                        base_alpha = dt_adjusted_alpha(0.015, dt_sec, self.REF_DT)
                        self.base_hip_y = (1.0 - base_alpha) * self.base_hip_y + base_alpha * hip_y
                        self.base_sh_y = (1.0 - base_alpha) * self.base_sh_y + base_alpha * sh_y
                        self.base_torso_h = (1.0 - base_alpha) * self.base_torso_h + base_alpha * torso_h
            else:
                raw_dy = (self.base_sh_y - sh_y) * meters_per_norm

            deadzone = float(self.cfg.get('camera_y_deadzone_m', 0.025))
            if abs(raw_dy) <= deadzone:
                target = 0.0
            else:
                sign = 1.0 if raw_dy > 0.0 else -1.0
                target = sign * (abs(raw_dy) - deadzone)

            min_dy = float(self.cfg.get('camera_y_min_m', -0.82))
            default_max_dy = 0.48 if is_airborne else 0.32
            max_dy = float(self.cfg.get('camera_y_max_m', default_max_dy))
            if is_airborne and 'camera_y_max_m' not in self.cfg:
                max_dy = 0.48
            target = max(min_dy, min(max_dy, float(target)))

            raw_vy = (target - self._prev_target) / dt_sec
            a_d = cutoff_alpha(1.2, dt_sec)
            self._vel_y = self._vel_y + a_d * (raw_vy - self._vel_y)
            self._prev_target = target

            is_rising_from_squat = (self.offset < -0.22 and raw_vy > 0.65)
            eff_v = max(0.0, abs(self._vel_y) - 0.08)
            fc_y = 1.2 + 5.5 * eff_v + max(0.0, abs(raw_vy) - 0.8) * 3.0
            if is_airborne:
                fc_y = max(fc_y, 7.5)
            elif is_rising_from_squat:
                fc_y = max(fc_y, 7.0)
            cap_alpha = 0.92 if (is_airborne or is_rising_from_squat) else 0.85
            eff_alpha = min(cap_alpha, cutoff_alpha(fc_y, dt_sec))
            step_base = 0.22 if (is_airborne or is_rising_from_squat) else 0.14
            max_step = max(0.05, step_base * (dt_sec / self.REF_DT))
            delta = max(-max_step, min(max_step, target - self.offset))
            self.offset = self.offset + delta * eff_alpha
            return self.offset
        except Exception:
            return self.offset if self.valid else 0.0


def apply_camera_space_y_translation(
    joints, norm, tracker, cfg=None, dt=None, room_z_m=None, aspect_ratio=4.0 / 3.0, floor_y_norm=None
):
    """
    Translates all 20 joints vertically in Kinect space by the live squat/bounce/jump offset dy
    using a zero-NumPy scalar list comprehension.
    """
    if not joints or tracker is None:
        return joints
    dy = float(tracker.update(norm, dt=dt, room_z_m=room_z_m, aspect_ratio=aspect_ratio, floor_y_norm=floor_y_norm))
    if abs(dy) < 1e-5:
        return joints
    return [(float(j[0]), float(j[1]) + dy, float(j[2]), float(j[3])) for j in joints]


def apply_slot_snap(joints, cfg=None):
    """
    Make HipCenter X more decisive for Legacy's coach-slot assignment using a C0-continuous
    piecewise linear curve (zero discontinuity across the deadzone boundary).
    """
    if cfg is None or not cfg.get('slot_snap_enabled', False):
        return joints
    if not joints:
        return joints
    hip_x = float(joints[0][0])
    gain = float(cfg.get('slot_snap_gain', 1.0))
    dead = float(cfg.get('slot_snap_deadzone', 0.06))
    if abs(hip_x) <= dead:
        target_x = hip_x
    else:
        sign = 1.0 if hip_x >= 0.0 else -1.0
        target_x = sign * (dead + (abs(hip_x) - dead) * gain)
    dx = target_x - hip_x
    if abs(dx) < 1e-9:
        return [(float(j[0]), float(j[1]), float(j[2]), float(j[3])) for j in joints]
    return [(float(j[0]) + dx, float(j[1]), float(j[2]), float(j[3])) for j in joints]


class FaceFollowPTZ:
    """
    Software Pan-Tilt-Zoom (PTZ) auto-framing & Frustum-Aligned Face/Body Follower.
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
            ty += float(self.cfg.get('face_follow_y_bias', 0.06))
            tx = max(0.0, min(1.0, float(tx)))
            ty = max(0.0, min(1.0, float(ty)))
            a = max(0.02, min(1.0, float(self.cfg.get('face_follow_smoothing', 0.20))))
            if not self.valid:
                self.cx = tx
                self.cy = ty
                self.current_zoom = max(1.0, float(self.cfg.get('face_follow_zoom', 1.22)))
                self.valid = True
            else:
                deadzone = float(self.cfg.get('face_follow_deadzone', 0.018))
                disp = math.hypot(tx - self.cx, ty - self.cy)
                eff_a = a * 0.20 if disp < deadzone else a
                self.cx = self.cx * (1.0 - eff_a) + tx * eff_a
                self.cy = self.cy * (1.0 - eff_a) + ty * eff_a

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
                span_x = (max(xs) - min(xs)) + 0.18
                span_y = (max(ys) - min(ys)) + 0.16
                max_span = max(span_x, span_y)
                if max_span > (1.0 / base_zoom):
                    desired_zoom = max(1.0, min(base_zoom, 1.0 / max(0.5, max_span)))
                else:
                    desired_zoom = base_zoom

                zoom_diff = desired_zoom - self.current_zoom
                if zoom_diff < -0.025:
                    self.current_zoom = 0.86 * self.current_zoom + 0.14 * desired_zoom
                    self._zoom_hold_frames = 35
                elif zoom_diff > 0.040:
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

        if kinect_joints and len(kinect_joints) > 3:
            hx, hy, hz, _ = kinect_joints[3]
            hip_y = float(kinect_joints[0][1])
            z_safe = max(0.8, float(hz))
            y_frustum = max(0.15, min(0.75, float(hy) - max(0.0, hip_y - 0.05)))
            tu = 0.5 + (285.63 / 320.0) * (float(hx) / z_safe)
            tv = 0.5 - (285.63 / 240.0) * (y_frustum / z_safe)
            tu = max(0.15, min(0.85, float(tu)))
            tv = max(0.14, min(0.65, float(tv)))
            deadzone = float(self.cfg.get('face_follow_deadzone', 0.018))
            a_t = max(0.05, min(1.0, float(self.cfg.get('face_follow_smoothing', 0.20))))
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


__all__ = [
    "cutoff_alpha",
    "dt_adjusted_alpha",
    "SkeletonCalibrator",
    "CameraSpaceXTracker",
    "apply_camera_space_translation",
    "CameraSpaceYTracker",
    "apply_camera_space_y_translation",
    "apply_slot_snap",
    "FaceFollowPTZ",
]
