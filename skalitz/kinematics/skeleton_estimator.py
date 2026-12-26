"""
Unified Skeleton Estimator: one probabilistic fit instead of a chain of threshold-driven filters.

Every joint is a Kalman state (position + velocity) tracked by three motion models at once (still, dancing,
explosive); the weight of each model comes from how well it explains the measurements, not from speed thresholds.
  - Each coordinate enters with its own standard deviation: landmark confidence, monocular or stereo depth.
  - A hidden arm rides along with the torso (position and turn) while its own motion dies out.
  - Learned bone lengths and joint limits are applied to the estimate, moving first whatever is least certain
    (normally the depth).
  - The published pose is projected to the measured capture->publish latency, only as far as the velocity is
    statistically distinguishable from noise.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skalitz.kinematics.landmarks import JOINT_COUNT, SPINE_SHOULDER
from skalitz.kinematics.pose_filters import AdaptiveSmoother

Joint = Tuple[float, float, float, float]

# Kalman states exist for the 20 measured Kinect v2 joints only (the derived Neck / HandTip / Thumb are rebuilt
# from their parents after the fit). They are packed in JointType order with SpineShoulder in slot 2, so every
# limb joint (4..19) keeps its JointType index as its slot.
_MEASURED = (0, 1, SPINE_SHOULDER) + tuple(range(3, 20))
_N = len(_MEASURED)
_EXTREMITIES = (6, 7, 10, 11, 14, 15, 18, 19)
_ARMS = ((4, 5, 6, 7, "left"), (8, 9, 10, 11, "right"))
_LEGS = ((12, 13, 14), (16, 17, 18))
_LEGS_FULL = ((12, 13, 14, 15), (16, 17, 18, 19))
# (bone name, parent, child, joints carried along with the child)
_BONES = (
    ("upper_arm", 4, 5, (6, 7)), ("forearm", 5, 6, (7,)), ("hand", 6, 7, ()),
    ("upper_arm", 8, 9, (10, 11)), ("forearm", 9, 10, (11,)), ("hand", 10, 11, ()),
    ("thigh", 12, 13, (14, 15)), ("calf", 13, 14, (15,)), ("foot", 14, 15, ()),
    ("thigh", 16, 17, (18, 19)), ("calf", 17, 18, (19,)), ("foot", 18, 19, ()),
)


def _unpack(joints: Sequence[Joint], measured: Sequence[Joint]) -> List[Joint]:
    """Writes the measured-joint states back into the 25-joint skeleton (derived joints pass through)."""
    out = list(joints)
    for slot, j_id in enumerate(_MEASURED):
        out[j_id] = tuple(measured[slot])
    return out


class UnifiedSkeletonEstimator(AdaptiveSmoother):
    """
    Drop-in replacement for `SessionBodyCache.constrain` + `ArmTwoBoneIKSolver` + `AdaptiveSmoother.apply`.
    Inherits only the left/right identity guards, the torso frame and the 2D preview smoothing.
    """

    # Acceleration power density (m^2/s^3) of the still / dancing / explosive models
    ACCEL_PSD = (0.0043, 6.7, 77.0)
    # Depth changes are slower and noisier than image-plane ones
    ACCEL_PSD_Z_SCALE = 0.57
    # Expected model switches per second
    MODEL_SWITCH_HZ = 1.6

    # Measurement standard deviation (m) of a clearly visible joint
    SIGMA_XY = 0.013
    SIGMA_Z = 0.021
    EXTREMITY_SIGMA_SCALE = 1.30
    # Confidence below FULL_CONF inflates the deviation smoothly, up to HIDDEN_SIGMA_GAIN at conf 0.20
    FULL_CONF = 0.75
    HIDDEN_SIGMA_GAIN = 40.0
    # Systematic (non-averaging) depth / image error used to decide what a bone constraint moves
    BIAS_XY = 0.004
    BIAS_Z = 0.040
    BONE_SIGMA = 0.008

    # Image noise of a good camera, seen through the third difference of the positions (m)
    NOISE_REFERENCE = 0.011
    NOISE_TAU = 1.0
    MAX_NOISE_SCALE = 3.0
    # Monocular depth of the forearms and shins trembles far more than their image position (measured on a 4P
    # PS Camera session: wrist depth 2.4-3x rougher than x/y, against ~1.6x for the shoulders). Each joint's
    # depth roughness is learned against its own image roughness; the excess over the ratio of a good camera
    # (SIGMA_Z / SIGMA_XY) widens that joint's depth deviation. Without it the tremor passed as motion: in
    # calm moves 68% of the wrist speed sent to the game was depth back-and-forth, read as intense dancing.
    Z_NOISE_TAU = 2.0
    Z_NOISE_MAX = 5.0
    Z_ROUGH_CLIP = 0.6
    # A real reach moves the joint in the picture too, so the extra depth doubt fades as the joint's image-plane
    # speed grows (half of it left at this speed, m/s): calm joints get smooth depth, moving ones keep a quick one.
    Z_TRUST_SPEED = 0.5

    # The bone-length fit turns image-plane noise into depth: on a nearly flat forearm a 5 mm wobble in x/y
    # changes the missing depth sqrt(L^2 - flat^2) by centimetres, every frame (a 41 min 4P PS Camera
    # session: calm wrist depth 2.4x rougher than x/y after the filter). The correction the fit applies is
    # therefore eased over FIT_EASE_TAU (s) for a still joint; the easing fades as the joint speeds up (half of
    # it at FIT_EASE_SPEED m/s), so a real reach is not delayed.
    FIT_EASE_TAU = 0.15
    FIT_EASE_SPEED = 0.6

    # Jitter radius, as in the Kinect SDK's skeleton smoothing: a step smaller than the radius is shrunk by
    # step / radius, so zero-mean tremor collapses while a steady move keeps its full speed (behind by about
    # sqrt(step * radius)) and anything larger passes untouched. On the 41 min 4P session the stillest second
    # of the wrist still travelled 0.29 m/s, about ten times a real Kinect, and the game counted it as effort.
    # The radius is JITTER_K times each joint's mean frame-to-frame step, learned only while the joint is slow.
    JITTER_K = 2.5
    JITTER_MIN_M = 0.006
    JITTER_MAX_M = 0.05
    JITTER_LEARN_SPEED = 0.6
    JITTER_TAU = 3.0

    # Arm depth at rest. Recorded on 2026-12-25 (30 s standing still, Just Sweat): x/y of a hanging arm was as
    # still as a Kinect's (0.015-0.05 m/s) but the wrist depth wandered at 0.15 m/s, slowly (step correlation
    # 0.4), which the jitter radius cannot see and Legacy Lab still counted as effort. The depth of each arm
    # joint relative to its shoulder goes through an adaptive low-pass (cut-off ARM_Z_FC Hz plus ARM_Z_BETA Hz
    # per m/s of its own depth speed), then is held while the arm is still in the picture: inside
    # ARM_Z_REST_M it only drifts with ARM_Z_REST_TAU, a larger change drags it along at that distance, and
    # image-plane motion of the arm (from ARM_Z_MOVE_SPEED m/s, relative to the shoulder) releases it.
    # Replayed on that recording: still wrist 0.16 -> 0.09 m/s; normal dancing keeps its timing.
    ARM_Z_FC = 0.6
    ARM_Z_BETA = 3.0
    ARM_Z_REST_M = 0.05
    ARM_Z_REST_TAU = 0.8
    ARM_Z_MOVE_SPEED = 0.35

    # Leg depth at rest: hips and knees are 4 of the 8 articulations that Legacy Lab's EnergyFactor reads.
    # Monocular depth wander of knees/ankles relative to the hips (plus straight-leg bone-fit Z ripples)
    # otherwise leaks false lower-body energy into Just Sweat while standing still or doing arm-only moves.
    # Squats, marches and kicks move the knee/ankle rapidly in XY relative to the hip and release the hold;
    # a frontal kick straight toward the camera drags past LEG_Z_REST_M without blocking.
    LEG_Z_FC = 0.5
    LEG_Z_BETA = 2.5
    LEG_Z_REST_M = 0.055
    LEG_Z_REST_TAU = 0.9
    LEG_Z_MOVE_SPEED = 0.30

    # Squared, per-axis-normalised innovation from which a measurement starts losing weight
    OUTLIER_D2 = 4.0
    # Relative motion of a hidden arm decays with this time constant (s)
    HIDDEN_MOTION_TAU = 0.14
    # How much of the velocity variance is held against the prediction
    PREDICTION_CAUTION = 4.0
    MAX_PREDICTION_S = 0.060
    MAX_PREDICTION_M = 0.14
    REACQUIRE_TAU = 0.05

    # A published step that the estimated velocity cannot explain (m/s * dt) is spread over this time (s)
    MAX_JOLT = 4.1
    JOLT_TAU = 0.030
    JOLT_SPEED_GAIN = 1.8   # fast motion also changes speed faster

    MIN_ELBOW_COS = -0.87   # cos(angle between upper arm and forearm): flexion stops near 150 deg

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._clear_state()

    def _clear_state(self) -> None:
        self._x: Optional[np.ndarray] = None       # (models, joints, axes)
        self._v: Optional[np.ndarray] = None
        self._pp: Optional[np.ndarray] = None
        self._pv: Optional[np.ndarray] = None
        self._vv: Optional[np.ndarray] = None
        self._mu: Optional[np.ndarray] = None      # (models, joints)
        self._prev_meas: Optional[np.ndarray] = None
        self._was_outlier = np.zeros(_N, dtype=bool)
        self._recent: List[np.ndarray] = []        # last three measurements, newest last
        self._noise_rough: Optional[float] = None
        self.noise_scale = 1.0
        self._z_rough: Optional[np.ndarray] = None   # per joint, mean |third difference| of the depth
        self._xy_rough: Optional[np.ndarray] = None  # per joint, the same in the image plane
        self.z_noise_scale = np.ones(_N)
        self._offset = np.zeros((_N, 3))           # decaying blend after a re-acquisition
        self._torso_prev: Optional[np.ndarray] = None
        self._out: Optional[np.ndarray] = None     # last published pose
        self._jolt = np.zeros((_N, 3))
        self._fit_shift: Optional[np.ndarray] = None   # eased correction of the body fit, per joint
        self._jit_out: Optional[np.ndarray] = None     # last output of the jitter radius
        self._jit_prev: Optional[np.ndarray] = None    # last pose before it
        self._jit_rough: Optional[np.ndarray] = None   # per joint, mean frame-to-frame step while slow
        self.jitter_radius = np.full(_N, 0.0)
        self._az: Optional[np.ndarray] = None   # per arm joint: filtered depth, its speed, held depth, xy, xy speed
        self._lz: Optional[np.ndarray] = None   # per leg joint: filtered depth, its speed, held depth, xy, xy speed
        self.last_prediction_sec = 0.0

    def reset(self, preserve_reacquire: bool = False) -> None:
        super().reset(preserve_reacquire=preserve_reacquire)
        self._clear_state()

    # ------------------------------------------------------------------ public

    def apply(  # type: ignore[override]
        self,
        joints: Sequence[Joint],
        dt: Optional[float] = None,
        body_cache: Any = None,
        measured_latency_ms: Optional[float] = None,
        depth_sigma: Optional[Dict[int, float]] = None,
        stereo_arm_z_sign: Optional[Dict[int, float]] = None,
        target_latency_ms: float = 0.0,
        **_unused: Any,
    ) -> List[Joint]:
        """
        Fuses one frame. `depth_sigma` gives the standard deviation (m) of joints whose depth was measured by
        stereo; every other joint uses the monocular value.
        """
        if len(joints) != JOINT_COUNT:
            return super().apply(joints, dt=dt, measured_latency_ms=measured_latency_ms)
        now = time.perf_counter()
        if self._x is None:
            return self._start(joints, now)

        if dt is None:
            raw = now - self.last_time if self.last_time is not None else self.REF_DT
            dt_sec = self.REF_DT if raw < 0.002 else raw
        else:
            dt_sec = float(dt)
        dt_sec = min(0.25, max(0.004, dt_sec))
        self.last_time = now

        # Left/right identity is a discrete decision, taken before any measurement is fused
        guard_dt = min(0.10, dt_sec)
        joints = self._enforce_3d_spin_continuity(joints, guard_dt)
        _, spin_active = self._update_spin_state(joints, guard_dt)
        self._update_torso_frame(joints, guard_dt)
        joints = self._guard_arm_entanglement(joints, spin_active=spin_active)
        joints = self._guard_cross_arm_trajectory(joints, guard_dt)
        joints = self._guard_arm_crossover_layers(joints, guard_dt)

        meas = np.array([joints[i] for i in _MEASURED], dtype=np.float64)
        conf = meas[:, 3]
        z = meas[:, :3]
        trust = self._leg_evidence(self._arm_evidence(conf))
        self._observe_noise(z, dt_sec)
        sigma = self._measurement_sigma(trust, depth_sigma)
        hidden = np.clip((0.50 - trust) / 0.25, 0.0, 1.0)

        self._mix_models(dt_sec)
        self._predict(dt_sec, hidden)
        self._update(z, sigma, dt_sec)

        x, v, pp, vv = self._combined()
        self.prev_joints = _unpack(joints, [(p[0], p[1], p[2], c) for p, c in zip(x.tolist(), conf.tolist(), strict=True)])

        horizon = self._prediction_horizon(measured_latency_ms, target_latency_ms=target_latency_ms)
        out = x + self._prediction(v, vv, horizon)
        if self._offset.any():
            self._offset *= math.exp(-dt_sec / self.REACQUIRE_TAU)
            self._offset[np.abs(self._offset) < 1e-4] = 0.0
            out = out + self._offset

        out = self._absorb_jolts(out, v, dt_sec)

        spread = pp + np.array([self.BIAS_XY ** 2, self.BIAS_XY ** 2, self.BIAS_Z ** 2])
        if depth_sigma:
            for j, s in depth_sigma.items():
                spread[j, 2] = pp[j, 2] + float(s) ** 2
        pts = self._fit_body(
            out.tolist(),
            spread.tolist(),
            body_cache,
            hidden.tolist(),
            stereo_arm_z_sign=stereo_arm_z_sign,
        )
        pts = self._ease_fit(out, pts, v, dt_sec)
        pts = self._rest_arm_depth(pts, dt_sec)
        pts = self._rest_leg_depth(pts, dt_sec)
        pts = self._jitter_radius(pts, v, dt_sec)
        hid = hidden.tolist()
        return _unpack(joints, [
            (p[0], p[1], p[2], max(c, 0.32) if (h > 0.0 and 5 <= j <= 11 and j != 8) else c)
            for j, (p, c, h) in enumerate(zip(pts, conf.tolist(), hid, strict=True))
        ])

    # ------------------------------------------------------------------ filter

    def _start(self, joints: Sequence[Joint], now: float) -> List[Joint]:
        pos = np.array([joints[i] for i in _MEASURED], dtype=np.float64)[:, :3]
        m = len(self.ACCEL_PSD)
        self._x = np.repeat(pos[None], m, axis=0)
        self._v = np.zeros((m, _N, 3))
        self._pp = np.full((m, _N, 3), self.SIGMA_Z ** 2)
        self._pv = np.zeros((m, _N, 3))
        self._vv = np.full((m, _N, 3), 1.0)
        self._mu = np.full((m, _N), 1.0 / m)
        self._prev_meas = pos
        self._was_outlier[:] = False
        saved, saved_ts = self._reacquire_from_joints, self._reacquire_saved_ts
        self._reacquire_from_joints = None
        self._reacquire_saved_ts = None
        self._offset = np.zeros((_N, 3))
        if saved is not None and saved_ts is not None and len(saved) == JOINT_COUNT and (now - saved_ts) <= 2.0:
            self._offset = 0.65 * (np.array([saved[i] for i in _MEASURED], dtype=np.float64)[:, :3] - pos)
        self.last_time = now
        self._update_spin_state(joints, self.REF_DT)
        self._update_torso_frame(joints, self.REF_DT)
        self._torso_prev = self._torso_matrix()
        self._out = pos + self._offset
        self._jolt = np.zeros((_N, 3))
        self._fit_shift = None
        self._jit_out = None
        self._jit_prev = None
        self._az = None
        self._lz = None
        self.prev_joints = [tuple(j) for j in joints]
        return _unpack(joints, [
            (p[0], p[1], p[2], float(joints[i][3])) for p, i in zip((pos + self._offset).tolist(), _MEASURED, strict=True)
        ])

    def _observe_noise(self, z: np.ndarray, dt: float) -> None:
        """
        Learns how noisy this camera/lighting really is. The third difference removes smooth motion and the median
        over the body ignores the limbs that are moving, so dancing is not mistaken for noise.
        """
        self._recent.append(z)
        if len(self._recent) < 4:
            return
        a, b, c, d = self._recent
        self._recent = [b, c, d]
        third = d - 3.0 * c + 3.0 * b - a
        rough = float(np.median(np.abs(third[:, :2]))) * 1.4826
        alpha = 1.0 - math.exp(-dt / self.NOISE_TAU)
        self._noise_rough = rough if self._noise_rough is None else self._noise_rough + alpha * (rough - self._noise_rough)
        self.noise_scale = min(self.MAX_NOISE_SCALE, max(1.0, self._noise_rough / self.NOISE_REFERENCE))

        mag = np.minimum(np.abs(third), self.Z_ROUGH_CLIP)
        rz, rxy = mag[:, 2], mag[:, :2].mean(axis=1)
        if self._z_rough is None or self._xy_rough is None:
            self._z_rough, self._xy_rough = rz.copy(), rxy.copy()
        else:
            beta = 1.0 - math.exp(-dt / self.Z_NOISE_TAU)
            self._z_rough += beta * (rz - self._z_rough)
            self._xy_rough += beta * (rxy - self._xy_rough)
        ratio = self._z_rough / np.maximum(self._xy_rough, 0.5 * self.NOISE_REFERENCE)
        self.z_noise_scale = np.clip(ratio * (self.SIGMA_XY / self.SIGMA_Z), 1.0, self.Z_NOISE_MAX)

    @staticmethod
    def _arm_evidence(conf: np.ndarray) -> np.ndarray:
        """A half-visible elbow whose wrist is hidden belongs to a hidden arm: do not trust it on its own."""
        trust = conf.copy()
        for _, el, wr, _, _ in _ARMS:
            doubt = min(1.0, max(0.0, (0.65 - conf[el]) / 0.15))
            trust[el] -= doubt * max(0.0, conf[el] - (conf[wr] + 0.05))
        return trust

    @staticmethod
    def _leg_evidence(conf: np.ndarray) -> np.ndarray:
        """A half-visible knee whose ankle is hidden belongs to a hidden/cropped leg: trust it less."""
        trust = conf.copy()
        for _, kn, ak, _ in _LEGS_FULL:
            doubt = min(1.0, max(0.0, (0.65 - conf[kn]) / 0.15))
            trust[kn] -= doubt * max(0.0, conf[kn] - (conf[ak] + 0.05))
        return trust

    def _measurement_sigma(self, conf: np.ndarray, depth_sigma: Optional[Dict[int, float]]) -> np.ndarray:
        lack = np.clip((self.FULL_CONF - conf) / (self.FULL_CONF - 0.20), 0.0, 1.0)
        gain = 1.0 + self.HIDDEN_SIGMA_GAIN * lack ** 3
        sig = np.empty((_N, 3))
        # User smoothing preference: 0.75 is neutral, lower values trust each frame less
        calm = 1.0 + 1.2 * (0.75 - min(0.95, max(0.15, self.base_alpha)))
        sig[:, :2] = self.SIGMA_XY * calm
        sig[:, 2] = self.SIGMA_Z * calm
        sig[list(_EXTREMITIES)] *= self.EXTREMITY_SIGMA_SCALE
        doubt = self._depth_doubt()
        # This frame's own depth noise, whatever the landmark network's confidence: what is left once stereo
        # has pinned the arm's depth offset, since that offset correction does not remove the tremor
        frame_z = sig[:, 2] * self.noise_scale * doubt
        sig *= gain[:, None] * self.noise_scale
        sig[:, 2] *= doubt
        if depth_sigma:
            for j, s in depth_sigma.items():
                # Stereo depth does not depend on the landmark network's confidence. `s` is how well the
                # offset between stereo and the network is known, not the per-frame tremor of the depth fed
                # here (network depth + that offset), so the tremor is added back in
                sig[j, 2] = min(sig[j, 2], max(self.SIGMA_Z * 0.6, math.hypot(float(s), frame_z[j])))
        return sig

    def _depth_doubt(self) -> np.ndarray:
        """Per-joint depth deviation factor: the learned excess, faded while the joint moves across the picture."""
        scale = self.z_noise_scale
        if self._v is None or self._mu is None:
            return scale
        v = (self._mu[..., None] * self._v).sum(0)
        speed = np.hypot(v[:, 0], v[:, 1])
        return 1.0 + (scale - 1.0) / (1.0 + (speed / self.Z_TRUST_SPEED) ** 2)

    def _mix_models(self, dt: float) -> None:
        m = len(self.ACCEL_PSD)
        stay = math.exp(-self.MODEL_SWITCH_HZ * dt)
        trans = np.full((m, m), (1.0 - stay) / (m - 1))
        np.fill_diagonal(trans, stay)
        prior = trans.T @ self._mu                             # (m, joints)
        w = trans[:, :, None] * self._mu[:, None, :] / np.maximum(prior, 1e-12)[None]   # from, to, joint
        x0 = np.einsum("abj,ajk->bjk", w, self._x)
        v0 = np.einsum("abj,ajk->bjk", w, self._v)
        dx = self._x[:, None] - x0[None]
        dv = self._v[:, None] - v0[None]
        w4 = w[..., None]
        self._pp = (w4 * (self._pp[:, None] + dx * dx)).sum(0)
        self._pv = (w4 * (self._pv[:, None] + dx * dv)).sum(0)
        self._vv = (w4 * (self._vv[:, None] + dv * dv)).sum(0)
        self._x, self._v, self._mu = x0, v0, prior

    def _torso_matrix(self) -> np.ndarray:
        return np.array([self._torso_u_right, self._torso_u_up, self._torso_u_back]).T

    def _predict(self, dt: float, hidden: np.ndarray) -> None:
        carried = np.zeros((_N, 3))
        torso = self._torso_matrix()
        if self._torso_prev is not None and (hidden[5:12].any() or hidden[13:16].any() or hidden[17:20].any()):
            turn = torso @ self._torso_prev.T
            x_now = np.einsum("mj,mjk->jk", self._mu, self._x)
            v_now = np.einsum("mj,mjk->jk", self._mu, self._v)
            for sh, el, wr, hd, _ in _ARMS:
                for j in (el, wr, hd):
                    if hidden[j] > 0.0:
                        rel = x_now[j] - x_now[sh]
                        carried[j] = v_now[sh] + (turn @ rel - rel) / dt
            for hp, kn, ak, ft in _LEGS_FULL:
                for j in (kn, ak, ft):
                    if hidden[j] > 0.0:
                        rel = x_now[j] - x_now[hp]
                        carried[j] = v_now[hp] + (turn @ rel - rel) / dt
        self._torso_prev = torso

        rate = hidden[:, None] / self.HIDDEN_MOTION_TAU
        keep = np.exp(-rate * dt)
        span = np.where(rate > 1e-6, (1.0 - keep) / np.maximum(rate, 1e-6), dt)
        own = self._v - carried
        self._x = self._x + carried * dt + own * span
        self._v = carried + own * keep
        # Process noise of the hidden arm stays small: without evidence, it should not wander
        psd = np.array(self.ACCEL_PSD)[:, None, None] * np.array([1.0, 1.0, self.ACCEL_PSD_Z_SCALE])
        psd = psd * (1.0 - 0.97 * hidden)[None, :, None]
        pp, pv, vv = self._pp, self._pv, self._vv
        self._pp = pp + 2.0 * span * pv + span * span * vv + psd * dt ** 3 / 3.0
        self._pv = keep * (pv + span * vv) + psd * dt ** 2 / 2.0
        self._vv = keep * keep * vv + psd * dt

    def _update(self, z: np.ndarray, sigma: np.ndarray, dt: float) -> None:
        r = sigma * sigma
        innov = z - self._x
        x_mix, _, pp_mix, _ = self._combined()
        surprise = z - x_mix
        d2 = (surprise * surprise / (pp_mix + r)).max(axis=1)
        outlier = d2 > self.OUTLIER_D2
        # A second frame agreeing with the first one is a real move, not a glitch
        step = np.abs(z - self._prev_meas).max(axis=1)
        confirmed = outlier & self._was_outlier & (step < 0.10 + 4.0 * dt)
        loss = np.where(outlier & ~confirmed, d2 / self.OUTLIER_D2, 1.0)
        # Every axis of a displaced joint is suspect, not only the one that moved most
        r = r * (loss ** 2)[:, None]
        self._was_outlier = outlier & ~confirmed
        self._prev_meas = z

        s = self._pp + r
        log_l = -0.5 * (innov * innov / s + np.log(s)).sum(axis=2)
        log_l -= log_l.max(axis=0)
        mu = self._mu * np.exp(np.maximum(log_l, -30.0))
        self._mu = mu / np.maximum(mu.sum(axis=0), 1e-12)

        kp = self._pp / s
        kv = self._pv / s
        self._x = self._x + kp * innov
        self._v = self._v + kv * innov
        self._vv = self._vv - kv * self._pv
        self._pv = (1.0 - kp) * self._pv
        self._pp = (1.0 - kp) * self._pp

    def _combined(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = self._mu[..., None]
        x = (w * self._x).sum(0)
        v = (w * self._v).sum(0)
        pp = (w * (self._pp + (self._x - x) ** 2)).sum(0)
        vv = (w * (self._vv + (self._v - v) ** 2)).sum(0)
        return x, v, pp, vv

    # ------------------------------------------------------------------ prediction

    def _prediction_horizon(
        self,
        measured_latency_ms: Optional[float],
        target_latency_ms: float = 0.0,
    ) -> float:
        if measured_latency_ms is None:
            h = self.latency_lead_sec
        else:
            net_ms = max(0.0, float(measured_latency_ms) - max(0.0, float(target_latency_ms)))
            h = net_ms / 1000.0
        self.last_prediction_sec = min(self.MAX_PREDICTION_S, h)
        self._last_effective_lead_sec = self.last_prediction_sec
        return self.last_prediction_sec

    def _prediction(self, v: np.ndarray, vv: np.ndarray, horizon: float) -> np.ndarray:
        if horizon <= 1e-4:
            return np.zeros((_N, 3))
        # Wiener shrinkage: the part of the speed that the velocity variance cannot explain
        speed2 = np.stack([v[:, 0] ** 2 + v[:, 1] ** 2] * 2 + [v[:, 2] ** 2], axis=1)
        noise2 = np.stack([vv[:, 0] + vv[:, 1]] * 2 + [vv[:, 2]], axis=1)
        lead = v * horizon * (speed2 / (speed2 + self.PREDICTION_CAUTION * noise2 + 1e-9))
        norm = np.linalg.norm(lead, axis=1)
        return lead * np.minimum(1.0, self.MAX_PREDICTION_M / np.maximum(norm, 1e-9))[:, None]

    def _absorb_jolts(self, target: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
        """Spreads discontinuities over a few ms; motion the filter already knows about passes untouched."""
        self._jolt *= math.exp(-dt / self.JOLT_TAU)
        if self._out is not None:
            gap = target + self._jolt - (self._out + v * dt)
            size = np.linalg.norm(gap, axis=1)
            excess = np.maximum(0.0, size - (self.MAX_JOLT + self.JOLT_SPEED_GAIN * np.linalg.norm(v, axis=1)) * dt) / np.maximum(size, 1e-9)
            self._jolt -= gap * excess[:, None]
        self._out = target + self._jolt
        return self._out.copy()

    # ------------------------------------------------------------------ body fit

    def _rest_arm_depth(self, pts: List[List[float]], dt: float) -> List[List[float]]:
        """Adaptive low-pass plus rest hold of each arm joint's depth relative to its shoulder."""
        p = np.asarray(pts, dtype=np.float64)
        joints = [j for sh, el, wr, hd, _ in _ARMS for j in (el, wr, hd)]
        shoulders = [sh for sh, el, wr, hd, _ in _ARMS for _ in (el, wr, hd)]
        rel = p[joints, 2] - p[shoulders, 2]
        xy = p[joints, :2] - p[shoulders, :2]
        if self._az is None:
            self._az = np.zeros((len(joints), 6))
            self._az[:, 0] = rel
            self._az[:, 2] = rel
            self._az[:, 3:5] = xy
            return pts
        st = self._az
        speed = (rel - st[:, 0]) / dt
        st[:, 1] += (1.0 - math.exp(-2.0 * math.pi * dt)) * (speed - st[:, 1])
        fc = self.ARM_Z_FC + self.ARM_Z_BETA * np.abs(st[:, 1])
        st[:, 0] += (1.0 - np.exp(-2.0 * math.pi * fc * dt)) * (rel - st[:, 0])
        xy_speed = np.linalg.norm(xy - st[:, 3:5], axis=1) / dt
        st[:, 3:5] = xy
        st[:, 5] += (1.0 - math.exp(-dt / 0.15)) * (xy_speed - st[:, 5])
        gap = st[:, 0] - st[:, 2]
        far = np.abs(gap) > self.ARM_Z_REST_M
        st[:, 2] += np.where(far, gap - np.sign(gap) * self.ARM_Z_REST_M, (1.0 - math.exp(-dt / self.ARM_Z_REST_TAU)) * gap)
        moving = np.clip((st[:, 5] - 0.6 * self.ARM_Z_MOVE_SPEED) / (0.8 * self.ARM_Z_MOVE_SPEED), 0.0, 1.0)
        st[:, 2] += moving * (st[:, 0] - st[:, 2])
        p[joints, 2] = p[shoulders, 2] + st[:, 2]
        return p.tolist()

    def _rest_leg_depth(self, pts: List[List[float]], dt: float) -> List[List[float]]:
        """Adaptive low-pass plus rest hold of each leg joint's depth relative to its hip."""
        p = np.asarray(pts, dtype=np.float64)
        joints = [j for hp, kn, ak, ft in _LEGS_FULL for j in (kn, ak, ft)]
        hips = [hp for hp, kn, ak, ft in _LEGS_FULL for _ in (kn, ak, ft)]
        rel = p[joints, 2] - p[hips, 2]
        xy = p[joints, :2] - p[hips, :2]
        if self._lz is None:
            self._lz = np.zeros((len(joints), 6))
            self._lz[:, 0] = rel
            self._lz[:, 2] = rel
            self._lz[:, 3:5] = xy
            return pts
        st = self._lz
        speed = (rel - st[:, 0]) / dt
        st[:, 1] += (1.0 - math.exp(-2.0 * math.pi * dt)) * (speed - st[:, 1])
        fc = self.LEG_Z_FC + self.LEG_Z_BETA * np.abs(st[:, 1])
        st[:, 0] += (1.0 - np.exp(-2.0 * math.pi * fc * dt)) * (rel - st[:, 0])
        xy_speed = np.linalg.norm(xy - st[:, 3:5], axis=1) / dt
        st[:, 3:5] = xy
        st[:, 5] += (1.0 - math.exp(-dt / 0.15)) * (xy_speed - st[:, 5])
        gap = st[:, 0] - st[:, 2]
        far = np.abs(gap) > self.LEG_Z_REST_M
        st[:, 2] += np.where(far, gap - np.sign(gap) * self.LEG_Z_REST_M, (1.0 - math.exp(-dt / self.LEG_Z_REST_TAU)) * gap)
        moving = np.clip((st[:, 5] - 0.6 * self.LEG_Z_MOVE_SPEED) / (0.8 * self.LEG_Z_MOVE_SPEED), 0.0, 1.0)
        st[:, 2] += moving * (st[:, 0] - st[:, 2])
        p[joints, 2] = p[hips, 2] + st[:, 2]
        return p.tolist()

    def _jitter_radius(self, pts: List[List[float]], v: np.ndarray, dt: float) -> List[List[float]]:
        """Kinect-style jitter radius with a per-joint radius learned from the joint's own tremor."""
        raw = np.asarray(pts, dtype=np.float64)
        if self._jit_out is None or self._jit_prev is None:
            self._jit_out, self._jit_prev = raw, raw
            return pts
        frame_step = np.minimum(np.linalg.norm(raw - self._jit_prev, axis=1), 0.10)
        self._jit_prev = raw
        if self._jit_rough is None:
            self._jit_rough = frame_step.copy()
        else:
            slow = np.linalg.norm(v, axis=1) < self.JITTER_LEARN_SPEED
            beta = 1.0 - math.exp(-dt / self.JITTER_TAU)
            self._jit_rough[slow] += beta * (frame_step[slow] - self._jit_rough[slow])
        self.jitter_radius = np.clip(self.JITTER_K * self._jit_rough, self.JITTER_MIN_M, self.JITTER_MAX_M)
        step = raw - self._jit_out
        keep = np.minimum(1.0, np.linalg.norm(step, axis=1) / self.jitter_radius)
        self._jit_out = self._jit_out + step * keep[:, None]
        return self._jit_out.tolist()

    def _ease_fit(self, before: np.ndarray, fitted: List[List[float]], v: np.ndarray, dt: float) -> List[List[float]]:
        """Eases the body fit's correction in time for still joints (see FIT_EASE_TAU)."""
        shift = np.asarray(fitted, dtype=np.float64) - before
        if self._fit_shift is None:
            self._fit_shift = shift
            return fitted
        speed = np.linalg.norm(v, axis=1)
        tau = self.FIT_EASE_TAU / (1.0 + (speed / self.FIT_EASE_SPEED) ** 2)
        self._fit_shift += (1.0 - np.exp(-dt / tau))[:, None] * (shift - self._fit_shift)
        return (before + self._fit_shift).tolist()

    def _fit_body(
        self,
        p: List[List[float]],
        var: List[List[float]],
        body_cache: Any,
        hidden: List[float],
        stereo_arm_z_sign: Optional[Dict[int, float]] = None,
    ) -> List[List[float]]:
        for sh, el, wr, hd, side in _ARMS:
            self._limit_arm(p, sh, el, wr, hd, side, hidden)
        if body_cache is not None:
            self._reconstruct_z_thrust(p, body_cache, hidden, stereo_arm_z_sign)
            for name, a, b, rest in _BONES:
                length = body_cache.get_bone_length(name)
                if length is not None:
                    self._fit_bone(p, var, a, b, rest, float(length))
        for hip, knee, ankle in _LEGS:
            self._limit_knee(p, hip, knee, ankle)
        return p

    @staticmethod
    def _reconstruct_z_thrust(
        p: List[List[float]],
        body_cache: Any,
        hidden: List[float],
        stereo_arm_z_sign: Optional[Dict[int, float]] = None,
    ) -> None:
        """
        Bone-Constrained Frontal Z-Thrust Reconstructor (< 0.02 ms/frame):
        When a visible forearm is strongly foreshortened in 2D camera XY (`flat_xy < 0.78 * L`)
        during a frontal punch/push toward the camera, restores the true forward `-Z` projection
        from the dancer's learned forearm length (`dz = -sqrt(L^2 - flat_xy^2)`). Uses stereo
        wrist/hand sign confirmation when available (`0.85` blend) or clear monocular forward
        sign (`0.55` blend), never pushing backward-pointing arms forward.
        """
        l_fo = body_cache.get_bone_length("forearm")
        if l_fo is None or not (0.16 <= float(l_fo) <= 0.42):
            return
        l_fo_f = float(l_fo)
        for _sh, el, wr, hd, _side in _ARMS:
            if hidden[wr] >= 0.50:
                continue
            dx = p[wr][0] - p[el][0]
            dy = p[wr][1] - p[el][1]
            dz = p[wr][2] - p[el][2]
            flat_fo = math.hypot(dx, dy)
            if flat_fo >= 0.78 * l_fo_f:
                continue

            st_rel = stereo_arm_z_sign.get(wr) if stereo_arm_z_sign else None
            if st_rel is not None and float(st_rel) <= -0.05:
                weight = 0.85
            elif dz <= -0.025:
                weight = 0.55
            else:
                continue

            want_dz = -math.sqrt(max(0.0, l_fo_f * l_fo_f - flat_fo * flat_fo))
            if want_dz < dz:
                boost = max(-0.18, (want_dz - dz) * weight)
                p[wr][2] += boost
                p[hd][2] += boost

    def _fit_bone(self, p, var, a, b, rest, length: float) -> None:
        """Moves the child (and what hangs from it) to the learned length along the least certain directions."""
        pa, pb, vb = p[a], p[b], var[b]
        d = [pb[k] - pa[k] for k in range(3)]
        cur = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if cur < 1e-4:
            return
        move = [0.0, 0.0, 0.0]
        if cur < length:
            # Foreshortened bone: the missing length is in depth, on the side the depth already points to
            flat2 = d[0] * d[0] + d[1] * d[1]
            want = math.sqrt(max(0.0, length * length - flat2))
            if want > abs(d[2]):
                sign_sure = d[2] * d[2] / (d[2] * d[2] + 0.15 * vb[2] + 1e-9)
                flat = math.sqrt(flat2)
                want_var = (flat * flat * (vb[0] + vb[1]) * 0.5 + (length * self.BONE_SIGMA) ** 2) / max(want * want, 1e-4)
                gain = sign_sure * vb[2] / (vb[2] + want_var)
                move[2] = (math.copysign(want, d[2]) - d[2]) * gain
                d[2] += move[2]
                cur = math.sqrt(flat2 + d[2] * d[2])
        if abs(cur - length) > 1e-4:
            # One-dimensional Kalman update with the length as the measurement
            n = [c / cur for c in d]
            denom = sum(n[k] * n[k] * vb[k] for k in range(3))
            err = length - cur
            if err > 0.0:
                err *= 0.5   # still short: most likely an unseen depth, do not stretch the image position
            gain = err / (denom + self.BONE_SIGMA ** 2)
            for k in range(3):
                move[k] += vb[k] * n[k] * gain
        for j in (b, *rest):
            q = p[j]
            q[0] += move[0]
            q[1] += move[1]
            q[2] += move[2]

    def _limit_arm(self, p, sh, el, wr, hd, side: str, hidden: List[float]) -> None:
        """Shoulder/elbow range and torso volume. Hidden arms obey fully; a clearly seen arm is left alone."""
        h = max(hidden[el], hidden[wr])
        if h <= 0.0:
            return
        s, c = p[sh], p[2]
        to_local, to_world = self._world_to_torso, self._torso_to_world
        e = list(to_local([p[el][k] - s[k] for k in range(3)]))
        w = list(to_local([p[wr][k] - s[k] for k in range(3)]))
        hand = [p[hd][k] - p[wr][k] for k in range(3)]
        l_up = math.sqrt(sum(a * a for a in e))
        l_fo = math.sqrt(sum((w[k] - e[k]) ** 2 for k in range(3)))
        if l_up < 0.05 or l_fo < 0.05:
            return
        e0, w0 = tuple(e), tuple(w)
        # Extension: about 60 deg behind the body with the arm low, almost none with the arm raised
        max_back = l_up * (0.87 if e[1] < -0.3 * l_up else 0.45)
        if e[2] > max_back:
            e[2] = max_back
            flat = math.hypot(e[0], e[1]) or 1e-6
            k = math.sqrt(max(0.0, l_up * l_up - max_back * max_back)) / flat
            e[0] *= k
            e[1] *= k
        f = [w[k] - e[k] for k in range(3)]
        n = math.sqrt(sum(a * a for a in f)) or 1e-6
        f = [a / n for a in f]
        u = [a / l_up for a in e]
        cosang = sum(f[k] * u[k] for k in range(3))
        if cosang < self.MIN_ELBOW_COS:
            side_v = [f[k] - cosang * u[k] for k in range(3)]
            sn = math.sqrt(sum(a * a for a in side_v))
            if sn > 1e-4:
                need = math.sqrt(1.0 - self.MIN_ELBOW_COS ** 2)
                f = [self.MIN_ELBOW_COS * u[k] + need * side_v[k] / sn for k in range(3)]
        w = [e[k] + f[k] * l_fo for k in range(3)]
        # Torso volume: an elliptic cylinder the wrist cannot be inside of; leave by the side it is already on
        sh_c = to_local([s[k] - c[k] for k in range(3)])
        wx, wy, wz = w[0] + sh_c[0], w[1] + sh_c[1], w[2] + sh_c[2]
        if -0.55 < wy < 0.02:
            inside = (wx / 0.17) ** 2 + (wz / 0.11) ** 2
            if inside < 1.0:
                edge = 0.11 * math.sqrt(max(0.0, 1.0 - (wx / 0.17) ** 2))
                w[2] += (edge if wz >= 0.0 else -edge) - wz
        de = to_world([(e[k] - e0[k]) * h for k in range(3)])
        dw = to_world([(w[k] - w0[k]) * h for k in range(3)])
        for k in range(3):
            p[el][k] += de[k]
            p[wr][k] += dw[k]
            p[hd][k] = p[wr][k] + hand[k]

    def _limit_knee(self, p, hip, knee, ankle) -> None:
        """A knee bends forward: it may not sit behind the hip-ankle line, whichever way the body is turned."""
        back = self._torso_u_back
        mid = [0.5 * (p[hip][k] + p[ankle][k]) for k in range(3)]
        behind = sum((p[knee][k] - mid[k]) * back[k] for k in range(3))
        if behind > 0.04:
            push = (behind - 0.04) * 0.8
            for k in range(3):
                p[knee][k] -= push * back[k]


__all__ = ["UnifiedSkeletonEstimator"]
