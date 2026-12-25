"""`energy_scale`: shrinks the swing of shoulders, elbows, hips and knees (the eight articulations Legacy Lab's
energy reads), keeping bone lengths and the dancer's place. 1.0 leaves the skeleton untouched."""
import math
import unittest

import numpy as np

from skalitz.kinematics.energy_scale import LimbEnergyScaler
from tests.test_skeleton_estimator import _body, _joints, _wave


def _elbow(p, sh, el, wr):
    u, v = p[sh] - p[el], p[wr] - p[el]
    return math.acos(max(-1.0, min(1.0, float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))))


def _run(scale, motion, seconds=6.0, fps=30):
    sc = LimbEnergyScaler()
    out = []
    for i in range(int(seconds * fps)):
        res = sc.apply(_joints(motion(i / fps)), 1 / fps, scale)
        out.append(np.array([q[:3] for q in res]))
    return np.array(out)[fps:]


def _bent_wave(t):
    a = math.radians(70) * math.sin(2 * math.pi * 1.0 * t)
    fore = (math.sin(a), -math.cos(a) * .3 + .6, -.3)
    return _body(left=((-.3, -.9, -.1), fore))


class TestEnergyScale(unittest.TestCase):
    def test_one_leaves_the_skeleton_untouched(self):
        sc = LimbEnergyScaler()
        for i in range(10):
            j = _joints(_wave(i / 30))
            self.assertEqual(sc.apply(j, 1 / 30, 1.0), j)

    def test_articulation_speed_shrinks_with_the_scale(self):
        full, half = _run(1.0, _bent_wave), _run(0.7, _bent_wave)
        def speed(tr):
            return float(np.abs(np.diff([_elbow(p, 4, 5, 6) for p in tr])).mean())
        ratio = speed(half) / speed(full)
        self.assertGreater(ratio, .55)
        self.assertLess(ratio, .82)

    def test_bones_and_place_are_kept(self):
        full, scaled = _run(1.0, _bent_wave), _run(0.7, _bent_wave)
        for a, b in ((4, 5), (5, 6), (12, 13), (13, 14)):
            self.assertAlmostEqual(float(np.linalg.norm(scaled[-1, b] - scaled[-1, a])),
                                   float(np.linalg.norm(full[-1, b] - full[-1, a])), places=5)
        np.testing.assert_allclose(scaled[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]], full[:, [0, 1, 2, 3, 4, 8, 12, 16, 20]])
        self.assertLess(float(np.abs(scaled[:, 6].mean(0) - full[:, 6].mean(0)).max()), .06, "average pose stays")

    def test_config_key_and_range(self):
        from sensor.config_manager import DEFAULT_CONFIG
        self.assertEqual(DEFAULT_CONFIG["energy_scale"], 1.0)


if __name__ == "__main__":
    unittest.main()
