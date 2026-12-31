"""
Skalitz Tracking Engine — Metric Calibration & Camera-Space Module.

Provides Multi-Tier Skeleton Height Calibration (SkeletonCalibrator),
continuous-time lateral/vertical Camera-Space Trackers (CameraSpaceXTracker,
CameraSpaceYTracker), and Coach Slot Snap.
"""
from __future__ import annotations

from collections import deque
import math
import time
from typing import Dict, Optional

import numpy as np

from skalitz.kinematics.landmarks import (
    JOINT_COUNT,
    SPINE_SHOULDER,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)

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


from skalitz.kinematics.play_space_calibrator import is_room_calibration_usable


def resolve_room_calibration_entry(cfg: Optional[dict], *, require_wizard: bool = False) -> Optional[dict]:
    """
    Looks up the active camera's saved `room_calibration_cache` profile from `cfg`.
    When `require_wizard=True`, returns the entry only if it passed the Skalitz Tuner
    safety gate (`is_room_calibration_usable`), preventing close-up/desk tests from
    affecting live tracking.
    """
    if not isinstance(cfg, dict) or not bool(cfg.get("room_memory_enabled", True)):
        return None
    cache = cfg.get("room_calibration_cache")
    if not isinstance(cache, dict) or not cache:
        return None
    rk = cfg.get("_room_key")
    if not rk:
        cmode = str(cfg.get("camera_mode", "")).strip().lower()
        cidx = cfg.get("camera_index", 0)
        if cmode:
            rk = f"{cmode}:{cidx}"
    entry = cache.get(rk) if rk else None
    if not isinstance(entry, dict) or not entry:
        return None
    if require_wizard and not is_room_calibration_usable(entry):
        return None
    return entry



def _clamp(v: float, lo: float, hi: float) -> float:
    """Scalar `float(np.clip(v, lo, hi))` without NumPy's per-call overhead; NaN stays NaN."""
    v = float(v)
    if v != v:
        return v
    return lo if v < lo else (hi if v > hi else v)


PITCH_WRONG_FRAMES = 90  # about 3 s
TORSO_PITCH_STEP = 1.0e-4   # rad per frame while only the torso is seen (about 10 degrees a minute)
PARTIAL_SCALE_FRAMES = 60


def _legs_extended(joints) -> bool:
    """Hips-to-ankles at least 1.4 x shoulders-to-hips (about 1.7 standing): not seated, not in a squat. Y grows down."""
    torso = joints[0][1] - joints[SPINE_SHOULDER][1]
    return torso > 0.0 and (joints[14][1] + joints[18][1]) * 0.5 - joints[0][1] >= 1.4 * torso


def _whole_body_leans_alike(joints, depth_gain: float) -> bool:
    """A tilted camera leans the torso and the legs by the same angle; a bow leans only one of them."""
    hip, sh_c = joints[0], joints[SPINE_SHOULDER]
    ank_y, ank_z = (joints[14][1] + joints[18][1]) * 0.5, (joints[14][2] + joints[18][2]) * 0.5
    torso = math.atan2((sh_c[2] - hip[2]) * depth_gain, hip[1] - sh_c[1])
    legs = math.atan2((hip[2] - ank_z) * depth_gain, ank_y - hip[1])
    return abs(torso - legs) <= 0.17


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
    HEAD_Z_LEASH_M = 0.12  # Max depth gap between the damped head and the body

    # Uncertainty-weighted stereo fusion (used by the unified skeleton estimator)
    DISPARITY_SIGMA_PX = 0.30          # sub-pixel matching error of a perfect match
    STEREO_FLOOR_M = 0.015             # calibration / torso-reference error that averaging does not remove
    LIMB_BIAS_SIGMA_M = 0.12           # typical error of the monocular arm depth ...
    LIMB_BIAS_TAU_S = 0.25             # ... and how long one value of it stays valid
    # The 0.30 px figure holds for a sharp, well matched joint. A blurred, swinging wrist matches 2-3 px off
    # now and then, which at 2 m is a 15-20 cm depth jump that the fusion took at face value (and that won over
    # the estimator's own depth doubt): the arm-depth error model lets the fused value move ~6 cm a frame, so a
    # noisy reading always looked like a real change. Real arm depth moves smoothly, matching noise does not: the
    # third difference of each joint's readings (torso-relative) measures their actual noise, and the excess over
    # `stereo_sigma` scales their variance.
    LIMB_SCATTER_TAU_S = 1.5
    LIMB_SCATTER_MAX = 100.0           # variance factor: up to 10x the standard deviation
    THIRD_DIFF_TO_SIGMA = 3.57         # E|d3| of white noise = sqrt(20) * sqrt(2/pi) * sigma

    def __init__(self, target_height_m=1.75, cfg=None):
        self.target_height_m = float(target_height_m)
        self.cfg = cfg or {}
        self.uncertainty_fusion = False  # True: weigh stereo by its own variance instead of on/off thresholds
        self.stereo_fb = 65.53           # calibrated focal length (815 px) * baseline (0.0804 m) at 1280px
        self.limb_depth_sigma = {}       # {joint: std-dev (m)} of arm depths measured by stereo on this frame
        self._reset_fusion()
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
        self._pitch_from_torso = False  # samples of a body whose legs were not seen
        self._pitch_wrong_n = 0         # frames in a row that agree with each other and not with camera_pitch_rad
        self._pitch_wrong_mean = 0.0
        self._partial_n = 0             # frames the size of a body without extended legs was averaged over
        self.room_wall_z_m = None       # Optional empty-room background wall depth (m) from Skalitz Tuner
        self.tuner_baseline_z_m = None  # Optional neutral standing Z (m) from Skalitz Tuner
        self._seed_room_pitch()

    def _seed_room_pitch(self) -> None:
        entry = resolve_room_calibration_entry(self.cfg, require_wizard=False)
        if not entry:
            return
        if "pitch_deg" in entry:
            try:
                p_deg = float(entry["pitch_deg"])
                if math.isfinite(p_deg) and -25.0 <= p_deg <= 25.0:
                    self.camera_pitch_rad = max(-0.384, min(0.384, math.radians(p_deg)))
                    self._pitch_seeded_from_room = True
                    self._pitch_drift_streak = 0
            except (TypeError, ValueError):
                pass
        # Full Skalitz Tuner profile seeding (guarded by safety gate against desk/bust calibrations)
        if is_room_calibration_usable(entry):
            bz = entry.get("baseline_z_m")
            if isinstance(bz, (int, float)) and not isinstance(bz, bool) and math.isfinite(float(bz)):
                bz_f = max(1.10, min(3.40, float(bz)))
                self.tuner_baseline_z_m = bz_f
                if str(self.cfg.get("camera_mode", "")).strip().lower() == "pscam":
                    self.stereo_baseline_z = bz_f
            wz = entry.get("empty_room_z_m")
            if isinstance(wz, (int, float)) and not isinstance(wz, bool) and math.isfinite(float(wz)):
                wz_f = float(wz)
                if 1.20 <= wz_f <= 6.00:
                    self.room_wall_z_m = wz_f

    def _reset_fusion(self) -> None:
        self.limb_depth_sigma = {}
        self._limb_bias_var = dict.fromkeys((5, 6, 9, 10), self.LIMB_BIAS_SIGMA_M ** 2)
        self._limb_scatter = dict.fromkeys((5, 6, 9, 10), 1.0)
        self._limb_reads: Dict[int, deque] = {j: deque(maxlen=4) for j in (5, 6, 9, 10)}
        self._limb_rough: Dict[int, Optional[float]] = dict.fromkeys((5, 6, 9, 10))
        self._room_vel = 0.0
        self._room_dt = 0.0
        self._room_var = (0.04, 0.0, 0.25)   # position, cross and velocity variance
        self._room_z_hist: deque = deque(maxlen=5)

    def stereo_sigma(self, z_m: float, conf: float) -> float:
        """Standard deviation (m) of a triangulated depth: grows with the square of distance and with a poor match."""
        quality = min(1.0, max(0.2, float(conf)))
        return math.hypot(self.STEREO_FLOOR_M, z_m * z_m / self.stereo_fb * self.DISPARITY_SIGMA_PX / (quality * quality))

    def limb_scatter(self, joint: int) -> float:
        """Learned variance factor of the stereo readings of an elbow or wrist (1 = as sharp as the model says)."""
        return self._limb_scatter.get(joint, 1.0)

    def _learn_limb_scatter(self, joint: int, rel_z: float, model_sigma: float, dt: float) -> None:
        reads = self._limb_reads[joint]
        reads.append(rel_z)
        if len(reads) < 4:
            return
        a, b, c, d = reads
        rough = min(0.8, abs(d - 3.0 * c + 3.0 * b - a))
        prev = self._limb_rough[joint]
        if prev is None:
            prev = rough
        else:
            prev += (1.0 - math.exp(-dt / self.LIMB_SCATTER_TAU_S)) * (rough - prev)
        self._limb_rough[joint] = prev
        seen_sigma = prev / self.THIRD_DIFF_TO_SIGMA
        self._limb_scatter[joint] = min(self.LIMB_SCATTER_MAX, max(1.0, (seen_sigma / max(model_sigma, 1e-3)) ** 2))

    def _fuse_limb_depth(self, joints, stereo_depths, ref_torso_z, origin_z, gain, dt) -> None:
        """Tracks the error of the monocular arm depth; every stereo reading counts as much as it deserves."""
        keep = math.exp(-dt / self.LIMB_BIAS_TAU_S)
        prior = self.LIMB_BIAS_SIGMA_M ** 2
        self.limb_depth_sigma = {}
        for j, bias in self._stereo_limb_corr.items():
            bias *= keep
            var = keep * keep * self._limb_bias_var[j] + (1.0 - keep * keep) * prior
            reading = stereo_depths.get(j) if (stereo_depths and ref_torso_z is not None) else None
            if reading is not None and 0.6 <= reading[2] <= 4.5 and -0.95 <= reading[2] - ref_torso_z <= 0.80:
                surprise = (float(reading[2]) - ref_torso_z) - (joints[j][2] - origin_z) * gain - bias
                model_sigma = self.stereo_sigma(float(reading[2]), float(reading[3]))
                self._learn_limb_scatter(j, float(reading[2]) - ref_torso_z, model_sigma, dt)
                noise = model_sigma ** 2 * self._limb_scatter[j]
                # A reading far from what both sources allow is probably the background: let it fade out
                oddity = surprise * surprise / (4.0 * (var + noise))
                if oddity > 1.0:
                    noise *= oddity * oddity
                k = var / (var + noise)
                bias += k * surprise
                var *= 1.0 - k
                self.limb_depth_sigma[j] = math.sqrt(var)
            self._stereo_limb_corr[j] = bias
            self._limb_bias_var[j] = var
        for wrist, hand in ((6, 7), (10, 11)):
            if wrist in self.limb_depth_sigma:
                self.limb_depth_sigma[hand] = self.limb_depth_sigma[wrist] + 0.01

    def _track_room_depth(self, stereo_depths, dt) -> None:
        """
        Outlier-resistant room distance tracker: weights textured head/face joints higher than
        plain-shirt torso patches, filters single-frame spikes through a 25-sample temporal median,
        and follows real forward/backward steps smoothly in < 0.8 s without jumping while standing.
        """
        # Include Head (3) with 1.5x weight: face/hair texture is far steadier than plain dark shirts
        # When Skalitz Tuner measured the empty background wall (`room_wall_z_m`), filter out
        # background wall bleed-through (`z >= wall - 0.12 m`) when dancer is clearly in front.
        wall_limit = (
            (self.room_wall_z_m - 0.12)
            if (self.room_wall_z_m is not None and (self.stereo_baseline_z is None or self.stereo_baseline_z < self.room_wall_z_m - 0.20))
            else None
        )
        joint_weights = ((3, 1.5), (0, 1.0), (1, 1.0), (SPINE_SHOULDER, 1.0), (4, 1.0), (8, 1.0), (12, 0.8), (16, 0.8))
        samples = [
            (
                float(stereo_depths[j][2]),
                jw / (self.stereo_sigma(float(stereo_depths[j][2]), float(stereo_depths[j][3])) ** 2),
            )
            for j, jw in joint_weights
            if j in stereo_depths
            and stereo_depths[j][3] >= 0.30
            and 0.8 <= stereo_depths[j][2] <= 4.5
            and (wall_limit is None or float(stereo_depths[j][2]) < wall_limit)
        ]
        if not samples and wall_limit is not None:
            # Fallback if dancer intentionally walked right up against the back wall
            samples = [
                (
                    float(stereo_depths[j][2]),
                    jw / (self.stereo_sigma(float(stereo_depths[j][2]), float(stereo_depths[j][3])) ** 2),
                )
                for j, jw in joint_weights
                if j in stereo_depths and stereo_depths[j][3] >= 0.30 and 0.8 <= stereo_depths[j][2] <= 4.5
            ]
        if not samples:
            return
        center = float(np.median([z for z, _ in samples]))
        # Joints away from the bulk of the body (arm or wall behind) lose weight smoothly
        samples = [(z, w / (1.0 + ((z - center) / 0.12) ** 2) ** 2) for z, w in samples]
        total = sum(w for _, w in samples)
        if total <= 1e-9:
            return
        z_meas = min(3.40, max(1.05, sum(z * w for z, w in samples) / total))

        self._room_z_hist.append(z_meas)
        z_med = float(np.median(self._room_z_hist))
        noise = 1.0 / total + self.STEREO_FLOOR_M ** 2

        if self.stereo_baseline_z is None:
            self.stereo_baseline_z = z_med
            self._room_vel = 0.0
            return

        # Constant-velocity Kalman over the 5-frame median: rejects plain-shirt spikes cleanly
        # while tracking smooth forward/backward walks with < 3 cm lag.
        dt_eff = max(0.004, min(0.10, float(dt)))
        p, c, v = self._room_var
        err = z_med - (self.stereo_baseline_z + self._room_vel * dt_eff)
        # Mild adaptive PSD on the spike-free median (never explodes on single-frame outliers)
        psd = 0.002 + 2.5 * min(1.0, (err / 0.14) ** 2)
        p, c, v = (
            p + 2.0 * dt_eff * c + dt_eff * dt_eff * v + psd * dt_eff ** 3 / 3.0,
            c + dt_eff * v + psd * dt_eff * dt_eff / 2.0,
            v + psd * dt_eff,
        )
        oddity = err * err / (6.0 * (p + noise))
        if oddity > 1.0:
            noise *= min(120.0, oddity * oddity)
        kp, kv = p / (p + noise), c / (p + noise)
        self.stereo_baseline_z = min(3.40, max(1.05, self.stereo_baseline_z + self._room_vel * dt_eff + kp * err))
        self._room_vel = max(-3.0, min(3.0, self._room_vel + kv * err))
        self._room_var = ((1.0 - kp) * p, (1.0 - kp) * c, v - kv * c)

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
        self._reset_fusion()
        self.camera_pitch_rad = 0.0
        self._pitch_samples = []
        self._pitch_seeded_from_room = False
        self._pitch_drift_streak = 0
        self._pitch_from_torso = False
        self._pitch_wrong_n = 0
        self._partial_n = 0
        self._seed_room_pitch()

    def observe_camera_pitch(self, joints, stereo_depths=None) -> bool:
        """
        Continuously estimates camera tilt angle (pitch around X) from clean upright standing frames
        so a high TV-mounted or low desk-mounted camera produces a gravity-level Kinect skeleton
        aligned with `vFloorClipPlane = (0, 1, 0, 0)`.
        When PlayStation 4 Camera `stereo_depths` include both shoulders and ankles (or hips),
        prefers true physical dual-sensor metric Z difference for exact TV-mount pitch leveling.
        """
        if not joints or len(joints) < JOINT_COUNT:
            return False
        hip = joints[0]
        sh_c = joints[SPINE_SHOULDER]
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
        ankles = ank_l[3] >= 0.55 and ank_r[3] >= 0.55
        # Seated, squatting or knees up: shoulders over ankles says nothing about the camera
        if ankles and not _legs_extended(joints):
            return False
        use_full = ankles and abs(ank_l[1] - ank_r[1]) <= 0.12
        used_stereo_pitch = False
        if stereo_depths and use_full:
            sh_zs = [stereo_depths[j][2] for j in (SPINE_SHOULDER, 4, 8) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
            sh_ys = [stereo_depths[j][1] for j in (SPINE_SHOULDER, 4, 8) if j in stereo_depths and stereo_depths[j][3] >= 0.55 and 0.8 <= stereo_depths[j][2] <= 4.5]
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
                if len(self._pitch_samples) >= 40 and not self._pitch_from_torso:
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

        # The torso alone leans with the dancer (chair, sofa, bending to the PC): only until the legs are seen once
        if use_full and self._pitch_from_torso:
            self._pitch_from_torso = False
            self._pitch_samples = []
        elif not use_full and not self._pitch_samples:
            self._pitch_from_torso = True

        # Auto-invalidate seeded room pitch if the physical camera was moved (> 4 deg for 10 clean frames)
        if self._pitch_seeded_from_room:
            if abs(clamped_pitch - self.camera_pitch_rad) > math.radians(4.0):
                if not use_full or _whole_body_leans_alike(joints, depth_gain):  # else a bow, not the camera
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
        if self._pitch_from_torso:
            # Legs never seen: a constant crawl settles on the usual posture (a median), whatever the size of a bow
            self.camera_pitch_rad += _clamp(target - self.camera_pitch_rad, -TORSO_PITCH_STEP, TORSO_PITCH_STEP)
            return True
        if not _whole_body_leans_alike(joints, depth_gain):
            self._pitch_wrong_n = 0  # a bow or a lunge, not the camera
            return False
        if abs(target - self.camera_pitch_rad) <= 0.18:
            self.camera_pitch_rad = 0.99 * self.camera_pitch_rad + 0.01 * target
            self._pitch_wrong_n = 0
            return True
        if self._pitch_wrong_n and abs(clamped_pitch - self._pitch_wrong_mean) <= math.radians(3.0):
            self._pitch_wrong_n += 1
            self._pitch_wrong_mean += (clamped_pitch - self._pitch_wrong_mean) / self._pitch_wrong_n
            if self._pitch_wrong_n >= PITCH_WRONG_FRAMES:  # far off and steady: learned wrong, or the camera was moved
                self.camera_pitch_rad = self._pitch_wrong_mean
                self._pitch_samples = [self._pitch_wrong_mean]
                self._pitch_wrong_n = 0
                return True
        else:
            self._pitch_wrong_mean = clamped_pitch
            self._pitch_wrong_n = 1
        return False

    def needs_calibration(self, ankles_in_frame: bool) -> bool:
        """True while the size is unknown, still being averaged, or may be upgraded to one taken from head to toe."""
        if not self.is_calibrated:
            return True
        return self.calibration_tier != "full_body" and (ankles_in_frame or self._partial_n < PARTIAL_SCALE_FRAMES)

    def _take_partial_scale(self, scale: float) -> None:
        """
        Size of a body seen without extended legs: the first frame counts at once, the next ones are averaged in, and
        then it stays (a seated body with its ankles in view was measured again from every single frame).
        """
        if self._partial_n < PARTIAL_SCALE_FRAMES:
            self._partial_n += 1
            self.scale = scale if self._partial_n == 1 else self.scale + (scale - self.scale) / self._partial_n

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
        if abs(sh_l[1] - sh_r[1]) > 0.12 or (hip[1] - head[1]) < 0.45 or not _legs_extended(joints):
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
            target_scale = _clamp(self.target_height_m / raw_height, 0.82, 1.42)
            self.scale = 0.90 * self.scale + 0.10 * target_scale
            self._scale_samples += 1
            return True
        return False

    def restart_height(self) -> None:
        """Another dancer: the height scale is learned again. The camera (pitch, room depth) is the same one."""
        self.is_calibrated = False
        self.calibration_tier = "none"
        self.scale = 1.15
        self._scale_samples = 0
        self._partial_n = 0

    def calibrate(self, joints, legs_visible=True, hips_visible=True):
        # joints: the 25 Kinect v2 joints (x, y, z, conf)
        head = joints[3]
        hip = joints[0]
        sh_c = joints[SPINE_SHOULDER]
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
            return _clamp(self.target_height_m / max(0.1, raw_h), lo, hi)

        # Tier 1: Full-body (Ankles visible & detected)
        if legs_visible and head[3] >= 0.25 and ank_l[3] >= 0.25 and ank_r[3] >= 0.25 and _legs_extended(joints):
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
                self._take_partial_scale(_clamp_scale(raw_height, partial=True))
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
                self._take_partial_scale(_clamp_scale(raw_height, partial=True))
                if hips_visible and hip[3] >= 0.25:
                    self.origin = [hip[0], hip[1], hip[2]]
                else:
                    self.origin = [sh_c[0], sh_c[1] + 0.45 / self.scale, sh_c[2]]
                self.is_calibrated = True
                self.calibration_tier = "upper_body"
                return True

        return False

    def transform(self, joints, stereo_depths=None, monocular_baseline_z=None, dt=None, depth_gain=None):
        dt_sec = min(0.25, max(0.004, float(dt))) if dt else _REF_DT_30HZ
        self._room_dt = min(0.25, self._room_dt + dt_sec)
        out = []
        hip = joints[0]
        if self.is_calibrated:
            scale = _clamp(self.scale, 0.82, 1.42)
            if hip[3] >= 0.25:
                origin_x, origin_y, origin_z = hip[0], hip[1], hip[2]
            else:
                origin_x, origin_y, origin_z = self.origin
        else:
            origin_x, origin_y, origin_z = hip[0], hip[1], hip[2]
            scale = _clamp(self.target_height_m / 1.55, 0.82, 1.42)

        hip_h = float(self.cfg.get('hip_height_m', 1.0))
        baseline_z = float(self.cfg.get('baseline_z_m', 2.0))
        depth_gain = float(self.cfg.get('depth_gain', 0.78) if depth_gain is None else depth_gain)
        torso_z_joints = (1, SPINE_SHOULDER, 4, 8, 12, 16)

        raw_torso_z = None
        if stereo_depths:
            torso_zs = []
            upper_zs = []
            lower_zs = []
            for j_cand in (0, 1, SPINE_SHOULDER, 3, 4, 8, 12, 16):
                if j_cand in stereo_depths:
                    _, _, cand_z, cand_conf = stereo_depths[j_cand]
                    if cand_conf >= 0.55 and 0.8 <= cand_z <= 4.5:
                        cz_f = float(cand_z)
                        if (
                            self.room_wall_z_m is not None
                            and self.stereo_baseline_z is not None
                            and self.stereo_baseline_z < self.room_wall_z_m - 0.20
                            and cz_f >= self.room_wall_z_m - 0.12
                        ):
                            continue
                        torso_zs.append(cz_f)
                        if cand_conf >= 0.65:
                            if j_cand in (SPINE_SHOULDER, 4, 8):
                                upper_zs.append(cz_f)
                            elif j_cand in (0, 12, 16):
                                lower_zs.append(cz_f)
            if torso_zs:
                raw_torso_z = float(np.median(torso_zs))
                self._last_raw_torso_z = raw_torso_z
                ref_z = _clamp(raw_torso_z, 1.75, 3.40)
                if self.uncertainty_fusion:
                    self._track_room_depth(stereo_depths, self._room_dt)
                    self._room_dt = 0.0
                elif self.stereo_baseline_z is None:
                    self.stereo_baseline_z = ref_z
                else:
                    raw_dz = ref_z - self.stereo_baseline_z
                    if abs(raw_dz) > 0.045:
                        eff_dz = math.copysign(abs(raw_dz) - 0.045, raw_dz)
                        dz = max(-0.035, min(0.035, eff_dz))
                        self.stereo_baseline_z = self.stereo_baseline_z + 0.12 * dz

                if upper_zs and lower_zs:
                    raw_lean = _clamp(float(np.median(upper_zs)) - float(np.median(lower_zs)), -0.22, 0.22)
                    d_lean = max(-0.025, min(0.025, raw_lean - self._stereo_lean_z_ema))
                    self._stereo_lean_z_ema = self._stereo_lean_z_ema + 0.18 * d_lean
                else:
                    self._stereo_lean_z_ema *= 0.90
        else:
            self._stereo_lean_z_ema *= 0.90

        ref_torso_z = raw_torso_z if raw_torso_z is not None else self._last_raw_torso_z
        if self.uncertainty_fusion:
            self._fuse_limb_depth(joints, stereo_depths, ref_torso_z, origin_z, scale * depth_gain, dt_sec)
        for j_limb in () if self.uncertainty_fusion else (5, 6, 9, 10):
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
                            # Responsive PS4 Stereo Z for frontal jabs/punches when high-confidence stereo
                            # agrees in direction with MediaPipe's monocular Z (still strictly outlier-gated).
                            high_conf_coherent = (
                                float(lconf) >= 0.78
                                and (rel_stereo_dz * rel_mono_dz) > 0.0
                                and abs(rel_stereo_dz) >= 0.06
                                and abs(rel_mono_dz) >= 0.04
                            )
                            req_streak = 1 if (is_rescued or high_conf_coherent) else 2
                            if self._stereo_limb_streak[j_limb] >= req_streak:
                                if high_conf_coherent:
                                    gain_corr = 0.65
                                    max_corr = 0.24
                                    step_lim = 0.055
                                    alpha_c = 0.55
                                else:
                                    gain_corr = 0.45
                                    max_corr = 0.16
                                    step_lim = 0.024
                                    alpha_c = 0.35
                                target_corr = _clamp(diff_z * gain_corr, -max_corr, max_corr)
                                prev_c = self._stereo_limb_corr[j_limb]
                                step_c = max(-step_lim, min(step_lim, target_corr - prev_c))
                                self._stereo_limb_corr[j_limb] = prev_c + alpha_c * step_c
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
            baseline_z = _clamp(float(monocular_baseline_z), 1.75, 3.40)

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
            elif idx in (SPINE_SHOULDER, 4, 8):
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
                raw_head_dz = _clamp((z - origin_z) * scale * (depth_gain * 0.15), -0.08, 0.08)
                target_head_z = baseline_z + raw_head_dz
                if self._head_z_ema is None:
                    self._head_z_ema = target_head_z
                else:
                    diff_h = target_head_z - self._head_z_ema
                    if abs(diff_h) > 0.025:
                        clamped_step = max(-0.015, min(0.015, diff_h))
                        self._head_z_ema = self._head_z_ema + 0.08 * clamped_step
                    # The damping above hides face-box zoom; the head must still follow the body in depth
                    self._head_z_ema = max(
                        baseline_z - self.HEAD_Z_LEASH_M, min(baseline_z + self.HEAD_Z_LEASH_M, self._head_z_ema)
                    )
                k_z = self._head_z_ema

            out.append((k_x, k_y, k_z, conf))
        return out


class CameraSpaceXTracker:
    """
    Tracks player horizontal movement in 2D camera normalized coordinates
    and computes the lateral offset (dx in meters) to translate the 3D skeleton.
    """
    REF_DT = 1.0 / 30.0
    BOOST_FULL_AT = 0.12   # image widths from the centre where the Small Space lateral boost is complete
    AUTO_FOV_MIN_SAMPLES = 15
    AUTO_FOV_SPAN_MIN_M = 1.65
    AUTO_FOV_SPAN_MAX_M = 3.10
    AUTO_FOV_NOMINAL_SHOULDER_M = 0.38

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_x = 0.0
        self._sh_w_samples: list[float] = []
        self._sh_w_ref: Optional[float] = None
        self._learned_span_x_m: Optional[float] = None
        self._room_center_x_offset: float = 0.0
        self._tuner_span_x_m: Optional[float] = None
        self._seed_from_room_cache()

    def _seed_from_room_cache(self) -> None:
        entry = resolve_room_calibration_entry(self.cfg, require_wizard=True)
        if not entry:
            return
        cx_off = entry.get("center_x_offset_norm")
        if isinstance(cx_off, (int, float)) and not isinstance(cx_off, bool) and math.isfinite(float(cx_off)):
            self._room_center_x_offset = max(-0.20, min(0.20, float(cx_off)))
        sp = entry.get("span_x_m")
        if isinstance(sp, (int, float)) and not isinstance(sp, bool) and math.isfinite(float(sp)):
            sp_clamped = max(self.AUTO_FOV_SPAN_MIN_M, min(self.AUTO_FOV_SPAN_MAX_M, float(sp)))
            self._tuner_span_x_m = sp_clamped
            self._learned_span_x_m = sp_clamped

    def reset(self):
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_x = 0.0
        self._sh_w_samples = []
        self._sh_w_ref = None
        self._learned_span_x_m = self._tuner_span_x_m

    def _observe_auto_fov_span(self, norm, shoulder_width_m=None) -> Optional[float]:
        """
        Passively estimates the camera's visible horizontal span (meters) at the dancer's
        standing distance from frontal 2D shoulder width (`span_x_m = shoulder_m / sh_w_norm`).
        Active only for monocular cameras (non-PS4) so narrow laptop webcams and wide USB
        webcams both deliver consistent 1:1 metric lateral movement without manual FOV setup.
        """
        if not self.cfg.get('camera_auto_fov_x_enabled', True):
            return None
        if str(self.cfg.get('camera_mode', '')).strip().lower() not in ('webcam', 'phone_cam'):
            return None
        if len(norm) <= RIGHT_SHOULDER:
            return self._learned_span_x_m
        ls = norm[LEFT_SHOULDER]
        rs = norm[RIGHT_SHOULDER]
        vis_l = float(getattr(ls, 'visibility', 1.0))
        vis_r = float(getattr(rs, 'visibility', 1.0))
        lx, rx = float(ls.x), float(rs.x)
        if min(vis_l, vis_r) < 0.70 or not (0.06 <= lx <= 0.94 and 0.06 <= rx <= 0.94):
            return self._learned_span_x_m
        sh_w = abs(rx - lx)
        if not (0.08 <= sh_w <= 0.45):
            return self._learned_span_x_m

        ref_sh_m = (
            float(shoulder_width_m)
            if (shoulder_width_m is not None and 0.26 <= float(shoulder_width_m) <= 0.56)
            else self.AUTO_FOV_NOMINAL_SHOULDER_M
        )

        if self._sh_w_ref is None:
            self._sh_w_samples.append(sh_w)
            if len(self._sh_w_samples) >= self.AUTO_FOV_MIN_SAMPLES:
                # Upper quartile (75th pct) rejects side-profile frames that shrink 2D shoulder width
                ordered = sorted(self._sh_w_samples)
                q75_idx = min(len(ordered) - 1, int(len(ordered) * 0.75))
                self._sh_w_ref = ordered[q75_idx]
                raw_span = ref_sh_m / max(0.05, self._sh_w_ref)
                self._learned_span_x_m = max(self.AUTO_FOV_SPAN_MIN_M, min(self.AUTO_FOV_SPAN_MAX_M, raw_span))
            return self._learned_span_x_m

        # Ignore side-profile turns (apparent shoulder width shrinks >25% below frontal reference)
        if sh_w < 0.75 * self._sh_w_ref:
            return self._learned_span_x_m

        self._sh_w_ref = 0.985 * self._sh_w_ref + 0.015 * sh_w
        raw_span = ref_sh_m / max(0.05, self._sh_w_ref)
        clamped_span = max(self.AUTO_FOV_SPAN_MIN_M, min(self.AUTO_FOV_SPAN_MAX_M, raw_span))
        if self._learned_span_x_m is None:
            self._learned_span_x_m = clamped_span
        else:
            self._learned_span_x_m = 0.97 * self._learned_span_x_m + 0.03 * clamped_span
        return self._learned_span_x_m

    def update(self, norm, dt=None, room_z_m=None, shoulder_width_m=None):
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

            ref_center_x = 0.5 + self._room_center_x_offset
            if self.cfg.get('camera_x_reverse_for_coach_selection', True):
                centered = ref_center_x - cam_x
            else:
                centered = cam_x - ref_center_x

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
                pinhole_span = max(1.80, min(2.75, 2.0 * z_clamped * math.tan(math.radians(hfov_deg * 0.5))))
                if self._tuner_span_x_m is not None and str(self.cfg.get('camera_mode', '')).lower() != 'pscam':
                    span_x_m = max(1.65, min(3.10, self._tuner_span_x_m))
                else:
                    span_x_m = pinhole_span
                target = centered * span_x_m
            else:
                auto_span = self._observe_auto_fov_span(norm, shoulder_width_m=shoulder_width_m)
                eff_range_m = (
                    auto_span
                    if auto_span is not None
                    else (self._tuner_span_x_m if self._tuner_span_x_m is not None else float(self.cfg.get('camera_x_range_m', 2.2)))
                )
                target = centered * eff_range_m

            if self.cfg.get('coach_assist_enabled', False):
                target = target * float(self.cfg.get('coach_assist_multiplier', 1.0))
            elif self.cfg.get('small_space_assist_enabled', False):
                # Small Space Assist: half a step is enough to change coach; small sways in the middle stay 1:1
                boost = max(1.0, min(1.8, float(self.cfg.get('small_space_lateral_boost', 1.40))))
                away = min(1.0, abs(centered) / self.BOOST_FULL_AT)
                target = target * (1.0 + (boost - 1.0) * away * away * (3.0 - 2.0 * away))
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


def apply_camera_space_translation(joints, norm, tracker, cfg=None, dt=None, room_z_m=None, shoulder_width_m=None):
    """
    Translates all 25 joints in Kinect space by the lateral camera-space offset dx
    using a zero-NumPy scalar list comprehension (preserves full float64 precision).
    """
    if not joints or tracker is None:
        return joints
    dx = float(tracker.update(norm, dt=dt, room_z_m=room_z_m, shoulder_width_m=shoulder_width_m))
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
    GRAVITY_MPS2 = 9.81
    BASELINE_KEEP_S = 3.0     # A dropout shorter than this keeps the standing reference
    STILL_STAND_S = 1.5       # Standing still this long re-learns the standing reference
    MAX_AIR_S = 1.0           # Off the floor line for longer is not a jump

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self.base_hip_y = None
        self.base_sh_y = None
        self.base_torso_h = None
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_y = 0.0
        self._was_airborne = False
        self._airborne_vy = 0.0
        self._baseline_lost_ts = None
        self._still_s = 0.0
        self._air_s = 0.0
        self._still_hip_y = None

    def reset(self, preserve_baseline=False):
        """`preserve_baseline` keeps the standing reference so re-acquiring mid-squat is not read as standing."""
        if preserve_baseline and self.base_hip_y is not None:
            if self._baseline_lost_ts is None:
                self._baseline_lost_ts = time.perf_counter()
        else:
            self.base_hip_y = None
            self.base_sh_y = None
            self.base_torso_h = None
            self._baseline_lost_ts = None
        self._still_s = 0.0
        self._air_s = 0.0
        self._still_hip_y = None
        self.offset = 0.0
        self.valid = False
        self._prev_target = 0.0
        self._vel_y = 0.0
        self._was_airborne = False
        self._airborne_vy = 0.0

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

            if not self.valid and self._baseline_lost_ts is not None:
                self.valid = (time.perf_counter() - self._baseline_lost_ts) <= self.BASELINE_KEEP_S
                self._baseline_lost_ts = None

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

            # Upright with extended legs and motionless: this IS the standing pose, whatever the old
            # reference says (dancer moved closer/farther). Squats, floor sits and bows never qualify.
            standing = False
            if hip_vis >= 0.30 and len(norm) > RIGHT_ANKLE:
                a_l, a_r = norm[LEFT_ANKLE], norm[RIGHT_ANKLE]
                if min(float(getattr(a_l, 'visibility', 1.0)), float(getattr(a_r, 'visibility', 1.0))) >= 0.45:
                    leg_h = 0.5 * (float(a_l.y) + float(a_r.y)) - hip_y
                    sh_dx = abs(float(sh_l.x) - float(sh_r.x))
                    standing = (
                        abs(float(a_l.y) - float(a_r.y)) <= 0.05
                        and torso_h >= 0.07
                        and torso_h >= 1.1 * sh_dx * float(aspect_ratio or (4.0 / 3.0))
                        and leg_h >= 1.4 * torso_h
                    )
            if standing and self._still_hip_y is not None and abs(hip_y - self._still_hip_y) <= 0.012:
                self._still_s += dt_sec
            else:
                self._still_s = 0.0
                self._still_hip_y = hip_y
            standing_still = self._still_s >= self.STILL_STAND_S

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

            # A jump lasts well under a second: longer means the dancer moved and the floor line is not theirs any more
            self._air_s = self._air_s + dt_sec if is_airborne else 0.0
            if self._air_s > self.MAX_AIR_S:
                is_airborne = False

            if standing_still:
                is_airborne = False
                still_alpha = dt_adjusted_alpha(0.05, dt_sec, self.REF_DT)
                self.base_hip_y += still_alpha * (hip_y - self.base_hip_y)
                self.base_sh_y += still_alpha * (sh_y - self.base_sh_y)
                self.base_torso_h += still_alpha * (torso_h - self.base_torso_h)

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

            # Ballistic Jump Physics Compensation (Extra #2 — 9.81 m/s^2):
            # Eliminates 2-3 frame EMA phase lag at jump apex and landing without false ground rebound.
            eff_target = target
            if is_airborne and bool(self.cfg.get('ballistic_jump_physics', True)):
                if not self._was_airborne:
                    self._airborne_vy = max(0.0, raw_vy, self._vel_y)
                else:
                    vy_phys = self._airborne_vy - self.GRAVITY_MPS2 * dt_sec
                    self._airborne_vy = 0.55 * vy_phys + 0.45 * raw_vy
                dt_lead = min(0.028, 1.15 * dt_sec)
                ballistic_y = target + self._airborne_vy * dt_lead - 0.5 * self.GRAVITY_MPS2 * (dt_lead * dt_lead)
                eff_target = max(min_dy, min(max_dy, ballistic_y))
                self._was_airborne = True
            else:
                self._was_airborne = False
                self._airborne_vy = 0.0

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
            delta = max(-max_step, min(max_step, eff_target - self.offset))
            self.offset = self.offset + delta * eff_alpha
            return self.offset
        except Exception:
            return self.offset if self.valid else 0.0


def apply_camera_space_y_translation(
    joints, norm, tracker, cfg=None, dt=None, room_z_m=None, aspect_ratio=4.0 / 3.0, floor_y_norm=None
):
    """
    Translates all 25 joints vertically in Kinect space by the live squat/bounce/jump offset dy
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
    Make SpineBase X more decisive for Legacy's coach-slot assignment using a C0-continuous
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


__all__ = [
    "cutoff_alpha",
    "dt_adjusted_alpha",
    "SkeletonCalibrator",
    "CameraSpaceXTracker",
    "apply_camera_space_translation",
    "CameraSpaceYTracker",
    "apply_camera_space_y_translation",
    "apply_slot_snap",
]
