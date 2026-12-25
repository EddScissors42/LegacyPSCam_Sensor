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
from tests.test_skeleton_estimator import _body, _cache, _joints

FOREARMS = [5, 6, 7, 9, 10, 11]


def _noisy(pose, rng):
    seen = pose.copy()
    seen += rng.normal(size=(25, 3)) * [.006, .006, .012]
    z = rng.normal(size=len(FOREARMS)) * .06
    spikes = rng.random(len(FOREARMS)) < .06
    z[spikes] += rng.choice([-.25, .25], size=int(spikes.sum()))
    seen[FOREARMS, 2] += z
    return seen


def _run(motion, seconds=8.0, fps=30, learn=True, seed=5, depth_sigma=None):
    rng = np.random.default_rng(seed)
    est = UnifiedSkeletonEstimator(base_alpha=.75)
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
            new = _fitted_run(pose, UnifiedSkeletonEstimator(base_alpha=.75))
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


def _fresh(tau):
    est = UnifiedSkeletonEstimator(base_alpha=.75)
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
