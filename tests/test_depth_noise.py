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

from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator
from tests.test_skeleton_estimator import _body, _joints

FOREARMS = [5, 6, 7, 9, 10, 11]


def _noisy(pose, rng):
    seen = pose.copy()
    seen += rng.normal(size=(25, 3)) * [.006, .006, .012]
    z = rng.normal(size=len(FOREARMS)) * .06
    spikes = rng.random(len(FOREARMS)) < .06
    z[spikes] += rng.choice([-.25, .25], size=int(spikes.sum()))
    seen[FOREARMS, 2] += z
    return seen


def _run(motion, seconds=8.0, fps=30, learn=True, seed=5):
    rng = np.random.default_rng(seed)
    est = UnifiedSkeletonEstimator(base_alpha=.75)
    if not learn:
        est.Z_NOISE_MAX = 1.0
    out = []
    for k in range(int(seconds * fps)):
        res = est.apply(_joints(_noisy(motion(k / fps), rng)), dt=1 / fps)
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


if __name__ == "__main__":
    unittest.main()
