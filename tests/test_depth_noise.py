"""
The skeleton estimator learns each joint's depth noise against its own image noise. Monocular depth of the
forearms trembles far more than their x/y (a 4P PS Camera session: wrist depth 2.4-3x rougher than x/y), and
that tremor reached the game as motion: in calm moves 68% of the wrist speed was depth back-and-forth, which
Just Sweat counted as intense dancing.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from skalitz.kinematics.calibration import SkeletonCalibrator
from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator
from tests.test_skeleton_estimator import _body, _cache, _joints, _wave

FOREARMS = [5, 6, 7, 9, 10, 11]


def _noisy(pose, rng):
    seen = pose.copy()
    seen += rng.normal(size=(25, 3)) * [.006, .006, .012]
    z = rng.normal(size=len(FOREARMS)) * .06
    spikes = rng.random(len(FOREARMS)) < .06
    z[spikes] += rng.choice([-.25, .25], size=int(spikes.sum()))
    seen[FOREARMS, 2] += z
    return seen


def _without_rest_hold(est):
    """Older checks measure one mechanism each: the arm depth rest hold would make both sides near zero."""
    est.ARM_Z_FC = 1e4
    est.ARM_Z_MOVE_SPEED = 1e-6
    return est


def _run(motion, seconds=8.0, fps=30, learn=True, seed=5, depth_sigma=None):
    rng = np.random.default_rng(seed)
    est = _without_rest_hold(UnifiedSkeletonEstimator(base_alpha=.75))
    if not learn:
        est.Z_NOISE_MAX = 1.0
    out = []
    for k in range(int(seconds * fps)):
        res = est.apply(_joints(_noisy(motion(k / fps), rng)), dt=1 / fps, depth_sigma=depth_sigma)
        out.append([res[j][:3] for j in range(25)])
    return est, np.array(out)[fps:]


def _speed(track, joint, fps=30):
    return float(np.linalg.norm(np.diff(track[:, joint], axis=0), axis=1).mean() * fps)


class TestDepthNoise(unittest.TestCase):
    def test_still_dancer_does_not_look_busy(self):
        _, old = _run(lambda t: _body(), learn=False)
        est, new = _run(lambda t: _body())
        self.assertGreater(est.z_noise_scale[10], 1.8, "the wrist depth noise was learned")
        self.assertLess(est.z_noise_scale[8], 1.4, "the shoulder keeps its normal depth trust")
        for wrist in (6, 10):
            self.assertLess(_speed(new, wrist), .65 * _speed(old, wrist))
            self.assertLessEqual(float(np.std(new[:, wrist, 2])), 1.05 * float(np.std(old[:, wrist, 2])))

    def test_a_stereo_pinned_arm_still_does_not_look_busy(self):
        """2026-12-25: stereo reports how well it knows the arm's depth offset (~1 cm), and that number used to
        replace the depth noise of the frame: the forearm tremor of the network depth went straight through."""
        pinned = {6: .012, 7: .022, 10: .012, 11: .022, 5: .015, 9: .015}
        _, old = _run(lambda t: _body(), learn=False)
        _, new = _run(lambda t: _body(), depth_sigma=pinned)
        for wrist in (6, 10):
            self.assertLess(_speed(new, wrist), .65 * _speed(old, wrist))

    def test_a_real_reach_forward_is_still_followed(self):
        def reach(t):
            k = min(1.0, max(0.0, (t - 5.0) / 0.3))
            fwd = (.05, -.15, -1.0)
            rest = (.2, -.95, -.1)
            d = tuple(r + k * (f - r) for r, f in zip(rest, fwd, strict=True))
            return _body(right=(d, d))

        _, new = _run(reach, seconds=6.5)
        z = new[:, 10, 2]
        z0, z1 = reach(0.0)[10, 2], reach(9.0)[10, 2]
        t = np.arange(len(z)) / 30 + 1.0
        reached = t[np.argmax((t > 5.0) & ((z - z0) / (z1 - z0) > 0.9))] - 5.0
        self.assertLess(reached, 0.32, "depth keeps up with a 0.3 s reach (0.21 s before, 0.36 s with constant doubt)")
        truth = reach(6.5)[10]
        self.assertLess(math.dist(new[-1, 10], truth), .08)
        # And the depth moved, not only x/y
        self.assertLess(new[-1, 10, 2], new[int(3.5 * 30), 10, 2] - .25)


def _fitted_run(motion, est, seconds=8.0, fps=30, seed=5):
    """Learned bones on, image noise only: whatever depth motion comes out was made by the body fit."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(int(seconds * fps)):
        seen = motion(k / fps) + rng.normal(size=(25, 3)) * [.006, .006, 0.0]
        res = est.apply(_joints(seen), dt=1 / fps, body_cache=_cache())
        out.append([res[j][:3] for j in range(25)])
    return np.array(out)[fps:]


class TestBodyFitDepth(unittest.TestCase):
    """2026-12-25, 41 min 4P PS Camera session: the bone-length fit turned the x/y wobble of a nearly flat
    forearm into depth back-and-forth every frame; gentle moves still filled Just Sweat's meter."""

    BENT = staticmethod(lambda t: _body(right=((.3, -.9, -.2), (.05, .3, -.95))))

    def test_image_noise_does_not_become_depth_motion(self):
        for pose in (lambda t: _body(), self.BENT):
            old = _fitted_run(pose, _fresh(1e-6))
            new = _fitted_run(pose, _without_rest_hold(UnifiedSkeletonEstimator(base_alpha=.75)))
            for j in (9, 10):
                self.assertLess(_z_speed(new, j), .75 * _z_speed(old, j))

    def test_a_reach_with_learned_bones_is_not_delayed(self):
        def reach(t):
            k = min(1.0, max(0.0, (t - 5.0) / 0.3))
            d = tuple(r + k * (f - r) for r, f in zip((.2, -.95, -.1), (.05, -.15, -1.0), strict=True))
            return _body(right=(d, d))

        times = []
        for tau in (1e-6, UnifiedSkeletonEstimator.FIT_EASE_TAU):
            z = _fitted_run(reach, _fresh(tau), seconds=6.5)[:, 10, 2]
            z0, z1 = reach(0.0)[10, 2], reach(9.0)[10, 2]
            t = np.arange(len(z)) / 30 + 1.0
            times.append(t[np.argmax((t > 5.0) & ((z - z0) / (z1 - z0) > 0.9))] - 5.0)
        self.assertLessEqual(times[1], times[0] + 1 / 30)


def _jitter_run(motion, k, seconds=10.0, fps=30, seed=3):
    rng = np.random.default_rng(seed)
    est = UnifiedSkeletonEstimator(base_alpha=.75)
    est.JITTER_K = k
    if k == 0.0:
        est.JITTER_MIN_M = 1e-9
    out, truth = [], []
    for i in range(int(seconds * fps)):
        pose = motion(i / fps)
        res = est.apply(_joints(pose + rng.normal(size=(25, 3)) * [.012, .012, .03]), dt=1 / fps, body_cache=_cache())
        out.append([q[:3] for q in res])
        truth.append(pose)
    return np.array(out)[2 * fps:], np.array(truth)[2 * fps:]


class TestJitterRadius(unittest.TestCase):
    """2026-12-25: the stillest second of a 41 min session still moved the wrist 0.29 m/s (a real Kinect: about
    0.03); a developer saw Legacy Lab's energy counter pinned at 100."""

    def test_a_still_wrist_stops_trembling(self):
        old, _ = _jitter_run(lambda t: _body(), 0.0)
        new, _ = _jitter_run(lambda t: _body(), UnifiedSkeletonEstimator.JITTER_K)
        for wrist in (6, 10):
            self.assertLess(_speed(new, wrist), .55 * _speed(old, wrist))

    def test_real_moves_keep_their_speed_and_place(self):
        for hz in (.3, 1.2):
            old, truth = _jitter_run(lambda t, hz=hz: _wave(t, hz), 0.0)
            new, _ = _jitter_run(lambda t, hz=hz: _wave(t, hz), UnifiedSkeletonEstimator.JITTER_K)
            self.assertGreater(_speed(new, 6), .97 * _speed(truth, 6))
            err_old = float(np.linalg.norm(old[:, 6] - truth[:, 6], axis=1).mean())
            err_new = float(np.linalg.norm(new[:, 6] - truth[:, 6], axis=1).mean())
            self.assertLess(err_new, err_old + .006)


def _wander_run(motion, hold, seconds=12.0, fps=30, seed=4):
    """Network depth of the forearm that wanders slowly (step correlation ~0.4), as recorded standing still."""
    rng = np.random.default_rng(seed)
    est = UnifiedSkeletonEstimator(base_alpha=.75)
    if not hold:
        _without_rest_hold(est)
    walk = np.zeros(6)
    out, truth = [], []
    for i in range(int(seconds * fps)):
        pose = motion(i / fps)
        seen = pose + rng.normal(size=(25, 3)) * [.006, .006, .012]
        walk = .85 * walk + rng.normal(size=6) * .02
        seen[[5, 6, 7, 9, 10, 11], 2] += walk
        res = est.apply(_joints(seen), dt=1 / fps, body_cache=_cache())
        out.append([q[:3] for q in res])
        truth.append(pose)
    return np.array(out)[2 * fps:], np.array(truth)[2 * fps:]


class TestArmDepthAtRest(unittest.TestCase):
    """2026-12-25 recording, 30 s standing still: arm x/y as still as a Kinect, wrist depth wandering at
    0.15 m/s; Legacy Lab's energy counter still rose."""

    def test_a_hanging_arm_stops_wandering_in_depth(self):
        old, _ = _wander_run(lambda t: _body(), hold=False)
        new, _ = _wander_run(lambda t: _body(), hold=True)
        for wrist in (6, 10):
            self.assertLess(_z_speed(new, wrist), .70 * _z_speed(old, wrist))

    def test_a_punch_toward_the_camera_from_rest_is_followed(self):
        def punch(t):
            k = min(1.0, max(0.0, (t - 6.0) / 0.3))
            fore = (.1, -.5 + .4 * k, -.2 - .75 * k)
            return _body(right=((.3, -.3, -.9), fore))

        new, truth = _wander_run(punch, hold=True, seconds=8.0)
        t = np.arange(len(new)) / 30 + 2.0
        z, z0, z1 = new[:, 10, 2], punch(0.0)[10, 2], punch(9.0)[10, 2]
        reached = t[np.argmax((t > 6.0) & ((z - z0) / (z1 - z0) > 0.8))] - 6.0
        self.assertLess(reached, 0.40)
        self.assertLess(abs(float(new[-1, 10, 2] - truth[-1, 10, 2])), .07)


def _fresh(tau):
    est = _without_rest_hold(UnifiedSkeletonEstimator(base_alpha=.75))
    est.FIT_EASE_TAU = tau
    return est


def _z_speed(track, joint, fps=30):
    return float(np.abs(np.diff(track[:, joint, 2])).mean() * fps)


def _stereo_run(wrist_noise, seconds=6.0, fps=30, learn=True, wrist_path=lambda t: 0.0, seed=2):
    """PS Camera fusion with a still torso at 2.2 m and stereo wrist readings around `wrist_path(t)`."""
    rng = np.random.default_rng(seed)
    cal = SkeletonCalibrator(cfg={"camera_pitch_compensation": False, "depth_gain": .78})
    cal.uncertainty_fusion = True
    cal.is_calibrated, cal.scale, cal.calibration_tier = True, 1.0, "upper_body"
    if not learn:
        cal.LIMB_SCATTER_MAX = 1.0
    joints = [(0.0, 0.0, 0.0, .95)] * 25
    corr, sig = [], []
    for k in range(int(seconds * fps)):
        d = {j: (0.0, 0.0, 2.2 + rng.normal() * .005, .9) for j in (0, 1, 2, 4, 8, 12, 16)}
        z = 2.2 + wrist_path(k / fps) + rng.normal() * wrist_noise
        if rng.random() < .08 * (wrist_noise > .02):
            z += rng.choice([-.2, .2])
        d[6] = (0.0, 0.0, z, .9)
        cal.transform(joints, stereo_depths=d, dt=1 / fps)
        corr.append(cal._stereo_limb_corr[6])
        sig.append(cal.limb_depth_sigma.get(6, 0.0))
    return cal, np.array(corr)[fps:], np.array(sig)[fps:]


class TestStereoLimbScatter(unittest.TestCase):
    def test_scattered_wrist_readings_are_trusted_less(self):
        cal, new, sig = _stereo_run(.07)
        _, old, sig_old = _stereo_run(.07, learn=False)
        self.assertGreater(cal.limb_scatter(6), 3.0)
        self.assertLess(float(np.abs(np.diff(new)).mean()), .75 * float(np.abs(np.diff(old)).mean()))
        self.assertGreater(float(sig.mean()), 1.4 * float(sig_old.mean()), "the estimator is told the depth is unsure")

    def test_sharp_readings_keep_full_trust_and_a_real_reach_is_followed(self):
        cal, _, _ = _stereo_run(.01)
        self.assertLess(cal.limb_scatter(6), 2.0)
        _, corr, _ = _stereo_run(.01, wrist_path=lambda t: -.30 if t >= 4.0 else 0.0)
        self.assertLess(corr[-1], -.25, "a consistent 30 cm reach still moves the wrist depth")


if __name__ == "__main__":
    unittest.main()
