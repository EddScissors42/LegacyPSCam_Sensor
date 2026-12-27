"""
Unified skeleton estimator and uncertainty-weighted stereo fusion, checked against synthetic motion whose true
position is known. No camera, game or Kinect is involved.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from skalitz.engine.player_slot import PlayerSlotState
from skalitz.kinematics.arm_surgery import ArmTwoBoneIKSolver
from skalitz.kinematics.body_cache import SessionBodyCache
from skalitz.kinematics.calibration import SkeletonCalibrator
from skalitz.kinematics.pose_filters import AdaptiveSmoother
from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator

UPPER, FORE, HAND = 0.28, 0.25, 0.09
_REST = (-0.2, -0.95, -0.1)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _body(left=(_REST, _REST), right=None, yaw=0.0, hip=(0.0, 1.0, 2.2)):
    """25 Kinect v2 joints (x right, y up, z away); arms as (upper arm, forearm) directions in the body frame."""
    right = right or tuple((-d[0], d[1], d[2]) for d in (_REST, _REST))
    p = np.zeros((25, 3))
    p[1], p[20], p[2], p[3] = (0, .25, 0), (0, .48, 0), (0, .605, 0), (0, .72, 0)
    for sign, sh, hp, (u, f) in ((-1, 4, 12, left), (1, 8, 16, right)):
        u, f = _unit(u), _unit(f)
        p[sh] = (sign * .18, .46, 0)
        p[sh + 1] = p[sh] + u * UPPER
        p[sh + 2] = p[sh + 1] + f * FORE
        p[sh + 3] = p[sh + 2] + f * HAND
        p[hp] = (sign * .10, -.02, 0)
        p[hp + 1] = p[hp] + np.array([0, -.42, -.01])
        p[hp + 2] = p[hp + 1] + np.array([0, -.40, .01])
        p[hp + 3] = p[hp + 2] + np.array([0, -.03, -.13])
    p[21] = p[22] = p[7]     # HandTip / Thumb ride along (rebuilt from the hand at the end)
    p[23] = p[24] = p[11]
    c, s = math.cos(yaw), math.sin(yaw)
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T + np.asarray(hip, float)


def _wave(t, hz=1.2):
    a = math.radians(80) * math.sin(2 * math.pi * hz * t)
    d = (-math.cos(a), math.sin(a), -.15)
    return _body((d, d))


def _joints(p, conf=.95, low=None):
    return [(*map(float, q), (low or {}).get(j, conf)) for j, q in enumerate(p)]


def _cache():
    cache = SessionBodyCache()
    for name, length in {"upper_arm": UPPER, "forearm": FORE, "hand": HAND, "thigh": .42, "calf": .40}.items():
        for _ in range(40):
            cache._bones[name].observe(length)
    return cache


class _Legacy:
    def __init__(self, fps):
        self.ik = ArmTwoBoneIKSolver()
        self.smoother = AdaptiveSmoother(base_alpha=.75, latency_lead_ms=14.0 if fps >= 50 else 0.0)

    def __call__(self, joints, dt, cache, latency_ms):
        joints = self.ik.solve(cache.constrain(joints, use_monocular_z_recovery=True), cache)
        return self.smoother.apply(joints, dt=dt, learned_hand_length=HAND, learned_forearm_length=FORE,
                                   measured_latency_ms=latency_ms)


class _Unified:
    def __init__(self, fps):
        self.est = UnifiedSkeletonEstimator(base_alpha=.75)

    def __call__(self, joints, dt, cache, latency_ms):
        return self.est.apply(joints, dt=dt, body_cache=cache, measured_latency_ms=latency_ms)


def _track(kind, motion, fps, latency, noise=1.0, seconds=6.0, seed=3):
    """Feeds delayed, noisy, depth-compressed measurements; returns wrist estimates and the truth right now."""
    rng, flt, cache = np.random.default_rng(seed), kind(fps), _cache()
    est, true = [], []
    for k in range(int(seconds * fps)):
        t = k / fps
        seen = motion(max(0.0, t - latency)).copy()
        seen[:, 2] = seen[0, 2] + (seen[:, 2] - seen[0, 2]) * .8
        seen += rng.normal(size=(25, 3)) * [.006 * noise, .006 * noise, .015 * noise]
        out = flt(_joints(seen), 1.0 / fps, cache, latency * 1000)
        est.append(out[6][:3])
        true.append(motion(t)[6])
    n = int(fps)
    return np.array(est)[n:], np.array(true)[n:]


def _rms(e):
    return float(np.sqrt((np.asarray(e) ** 2).sum(-1).mean()))


class TestUnifiedEstimator(unittest.TestCase):
    def test_follows_a_swing_closer_than_the_filter_chain(self):
        for fps, latency in ((60, .035), (30, .055)):
            with self.subTest(fps=fps):
                old, true = _track(_Legacy, _wave, fps, latency)
                new, _ = _track(_Unified, _wave, fps, latency)
                self.assertLess(_rms(new - true), .85 * _rms(old - true))
                self.assertLess(_rms(np.diff(new - true, axis=0)), 1.05 * _rms(np.diff(old - true, axis=0)))

    def test_is_calm_at_rest(self):
        est, _ = _track(_Unified, lambda t: _body(), 60, .035)
        self.assertLess(_rms((est - est.mean(0))[:, :2]), .006)
        self.assertLess(_rms(np.diff(est, axis=0)), .005)

    def test_learns_the_noise_of_a_bad_camera_but_not_from_dancing(self):
        def scale(motion, noise):
            est, rng = UnifiedSkeletonEstimator(), np.random.default_rng(0)
            for k in range(240):
                est.apply(_joints(motion(k / 60) + rng.normal(size=(25, 3)) * .004 * noise), dt=1 / 60)
            return est.noise_scale

        rest = scale(lambda t: _body(), .7)
        self.assertLess(scale(lambda t: _wave(t, 2.0), .7), 1.1 * rest)
        self.assertGreater(scale(lambda t: _body(), 1.4), 1.6 * rest)

    def test_single_frame_teleport_is_ignored_and_a_real_jump_is_accepted(self):
        side = _body(((-1, 0, -.1), (-1, 0, -.1)))
        for frames, check in ((1, lambda d: self.assertLess(d, .08)), (6, lambda d: self.assertGreater(d, .25))):
            est = UnifiedSkeletonEstimator()
            for _ in range(60):
                home = est.apply(_joints(_body()), dt=1 / 60)
            for _ in range(frames):
                out = est.apply(_joints(side), dt=1 / 60)
            check(math.dist(out[6][:3], home[6][:3]))

    def test_bone_lengths_stay_constant_and_lost_depth_is_recovered(self):
        punch = _body(((-.15, -.05, -1), (.05, 0, -1)))
        seen = punch.copy()
        seen[:, 2] = 2.2 + (seen[:, 2] - 2.2) * .6
        est, cache = UnifiedSkeletonEstimator(), _cache()
        for _ in range(60):
            out = est.apply(_joints(seen), dt=1 / 60, body_cache=cache)
        self.assertAlmostEqual(math.dist(out[5][:3], out[6][:3]), FORE, delta=.015)
        self.assertLess(abs(out[6][2] - punch[6][2]), .5 * abs(seen[6][2] - punch[6][2]))

    def test_hidden_arm_turns_with_the_torso_instead_of_freezing(self):
        arm = ((-1, -.1, 0), (-1, .1, 0))
        est, cache = UnifiedSkeletonEstimator(), _cache()
        for _ in range(60):
            out = est.apply(_joints(_body(arm)), dt=1 / 60, body_cache=cache)
        start = np.array(out[6][:3])
        low = {5: .25, 6: .15, 7: .15}
        for k in range(1, 46):
            real = _body(arm, yaw=math.radians(60) * min(1.0, k / 30))
            seen = real.copy()
            seen[[5, 6, 7]] = real[2] + np.array([0, -.2, 0])  # the network guesses "inside the chest"
            out = est.apply(_joints(seen, low=low), dt=1 / 60, body_cache=cache)
        self.assertLess(math.dist(out[6][:3], real[6]), .45 * math.dist(start, real[6]))
        self.assertGreater(out[6][3], .30)

    def test_hidden_wrist_stays_out_of_the_torso_and_knee_does_not_bend_back(self):
        est, cache = UnifiedSkeletonEstimator(), _cache()
        pose = _body()
        pose[5] = pose[2] + [-.16, -.25, .02]
        pose[6] = pose[2] + [.02, -.28, .02]
        pose[7] = pose[2] + [.08, -.28, .02]
        pose[13, 2] += .25
        for _ in range(60):
            out = est.apply(_joints(pose, low={5: .2, 6: .15, 7: .15}), dt=1 / 60, body_cache=None)
        dx, dz = out[6][0] - out[2][0], out[6][2] - out[2][2]
        self.assertGreater((dx / .17) ** 2 + (dz / .11) ** 2, .9)
        self.assertLess(out[13][2], pose[13, 2] - .08)
        self.assertIsNotNone(cache)

    def test_prediction_follows_the_measured_latency(self):
        def wrist_x(latency_ms):
            est = UnifiedSkeletonEstimator()
            for k in range(60):
                p = _body(hip=(k / 60, 1.0, 2.2))  # 1 m/s sideways
                out = est.apply(_joints(p), dt=1 / 60, measured_latency_ms=latency_ms)
            return out[6][0]

        base = wrist_x(0.0)
        lead20, lead40 = wrist_x(20.0) - base, wrist_x(40.0) - base
        self.assertAlmostEqual(lead40, 2 * lead20, delta=.003)
        self.assertTrue(.5 * .040 < lead40 < 1.05 * .040)  # never beyond the real displacement
        self.assertAlmostEqual(
            wrist_x(500.0), wrist_x(1000 * UnifiedSkeletonEstimator.MAX_PREDICTION_S), delta=1e-6)

    def test_kinect_target_latency_compensates_only_excess_delay(self):
        est = UnifiedSkeletonEstimator()
        p = _body()
        est.apply(_joints(p), dt=1 / 60, measured_latency_ms=25.0, target_latency_ms=30.0)
        # Under the 30 ms Kinect v2 target: zero extrapolation (no overshoot)
        est.apply(_joints(p), dt=1 / 60, measured_latency_ms=25.0, target_latency_ms=30.0)
        self.assertAlmostEqual(est.last_prediction_sec, 0.0, delta=1e-6)

        # PS4 Camera @ 60 FPS (~37 ms total vs 30 ms target -> ~7 ms lead)
        est.apply(_joints(p), dt=1 / 60, measured_latency_ms=37.0, target_latency_ms=30.0)
        self.assertAlmostEqual(est.last_prediction_sec, 0.007, delta=1e-6)

        # Webcam @ 30 FPS (~57 ms total vs 30 ms target -> ~27 ms lead)
        est.apply(_joints(p), dt=1 / 30, measured_latency_ms=57.0, target_latency_ms=30.0)
        self.assertAlmostEqual(est.last_prediction_sec, 0.027, delta=1e-6)

    def test_player_slot_latency_includes_shutter_and_ipc_wait(self):
        from skalitz.engine.player_slot import PlayerSlotState

        slot = PlayerSlotState(slot_index=0, cfg={"kinect_target_latency_ms": 30.0})
        slot._own_latency_ms = 2.0
        # 60 FPS (16.67 ms frame): 18 + 2 + 16.67 = 36.67 ms
        lat_60 = slot._estimated_end_to_end_latency_ms(18.0, 1.0 / 60.0)
        self.assertIsNotNone(lat_60)
        self.assertAlmostEqual(lat_60, 36.67, delta=0.2)

        slot30 = PlayerSlotState(slot_index=0, cfg={"kinect_target_latency_ms": 30.0})
        slot30._own_latency_ms = 2.0
        # 30 FPS (33.33 ms frame): 22 + 2 + 33.33 = 57.33 ms
        lat_30 = slot30._estimated_end_to_end_latency_ms(22.0, 1.0 / 30.0)
        self.assertIsNotNone(lat_30)
        self.assertAlmostEqual(lat_30, 57.33, delta=0.2)


class TestUncertaintyFusion(unittest.TestCase):
    def _calibrator(self):
        cal = SkeletonCalibrator(cfg={"camera_pitch_compensation": False, "depth_gain": .78})
        cal.uncertainty_fusion = True
        cal.is_calibrated, cal.scale, cal.calibration_tier = True, 1.0, "upper_body"
        return cal

    @staticmethod
    def _depths(room, wrist=0.0, conf=.9):
        d = {j: (0.0, 0.0, room, conf) for j in (0, 1, 2, 4, 8, 12, 16)}
        d[6] = (0.0, 0.0, room + wrist, conf)
        return d

    def test_stereo_error_grows_with_distance_and_with_a_poor_match(self):
        cal = self._calibrator()
        self.assertLess(cal.stereo_sigma(1.5, .9), cal.stereo_sigma(3.0, .9))
        self.assertLess(cal.stereo_sigma(2.0, .9), cal.stereo_sigma(2.0, .5))

    def test_arm_depth_moves_in_proportion_to_the_quality_of_the_reading(self):
        joints = [(0.0, 0.0, 0.0, .95)] * 25
        moved = []
        for conf in (.35, .60, .95):
            cal = self._calibrator()
            cal.transform(joints, stereo_depths=self._depths(2.2), dt=1 / 60)
            depths = self._depths(2.2, conf=.9)
            depths[6] = (0.0, 0.0, 2.1, conf)
            cal.transform(joints, stereo_depths=depths, dt=1 / 60)
            moved.append(-cal._stereo_limb_corr[6])
        self.assertTrue(0.0 < moved[0] < moved[1] < moved[2] <= .1)

    def test_background_reading_barely_moves_the_arm(self):
        cal, joints = self._calibrator(), [(0.0, 0.0, 0.0, .95)] * 25
        for _ in range(30):
            cal.transform(joints, stereo_depths=self._depths(2.2), dt=1 / 60)
        cal.transform(joints, stereo_depths=self._depths(2.2, wrist=.75), dt=1 / 60)
        self.assertLess(abs(cal._stereo_limb_corr[6]), .06)

    def test_room_depth_follows_a_walk_and_stays_still_when_standing(self):
        cal, joints, rng = self._calibrator(), [(0.0, 0.0, 0.0, .95)] * 25, np.random.default_rng(1)
        err, still = [], []
        for k in range(360):
            room = 2.2 + (.4 * math.sin(2 * math.pi * .35 * (k - 120) / 60) if k >= 120 else 0.0)
            cal.transform(joints, stereo_depths=self._depths(room + rng.normal() * .01), dt=1 / 60)
            (err if k >= 120 else still).append(cal.stereo_baseline_z - room)
        self.assertLess(float(np.sqrt(np.mean(np.square(err)))), .04)
        self.assertLess(float(np.std(still[40:])), .006)


class TestSlotIntegration(unittest.TestCase):
    def test_estimator_always_runs_even_with_the_retired_key_off(self):
        # unified_estimator_enabled is retired: the legacy smoother chain is gone,
        # so a stale "false" in an old config must not bring it back.
        for cfg in ({"camera_mode": "webcam"},
                    {"camera_mode": "webcam", "unified_estimator_enabled": False}):
            slot = PlayerSlotState(0, .75, 1.75, cfg)
            self.assertIsInstance(slot.smoother, UnifiedSkeletonEstimator)
            self.assertTrue(slot.calibrator.uncertainty_fusion)

    def test_latency_until_read_includes_the_wait_for_the_game(self):
        slot = PlayerSlotState(0, .75, 1.75, {"camera_mode": "webcam"})
        self.assertIsNone(slot._latency_until_read_ms(None, 1 / 30))
        self.assertAlmostEqual(slot._latency_until_read_ms(20.0, 1 / 30), 20.0 + 1000 / 60, delta=.1)


if __name__ == "__main__":
    unittest.main()
