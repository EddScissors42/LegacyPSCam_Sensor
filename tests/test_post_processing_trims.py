"""
Cheaper post-processing with the same results:
  1. Stereo joints: fast patch contrast and a narrow disparity search around each joint's last match,
     with the whole band again when the narrow one finds no clear peak.
  2. Scalar clamps without NumPy's per-call overhead in the identity features and the calibrator.
"""
from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from skalitz.kinematics import calibration
from skalitz.vision import player_reid
from skalitz.vision.stereo_matcher import PS4_STEREO_BASELINE_M, StereoDepthEngine, _patch_std

_JOINTS = {j: (300 + 30 * (j % 5), 200 + 35 * (j // 2), 0.9) for j in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18)}


def _pair(tex: np.ndarray, disparity: int):
    right = np.ascontiguousarray(tex[:, 150:1430])
    left = np.ascontiguousarray(tex[:, 150 - disparity:1430 - disparity])
    return left, right


class TestStereoNarrowSearch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.tex = cv2.GaussianBlur((rng.random((800, 1500)) * 255).astype(np.uint8), (5, 5), 0)

    def test_patch_std_matches_numpy(self):
        rng = np.random.default_rng(1)
        for size in (13, 19):
            patch = (rng.random((size, size)) * 255).astype(np.uint8)
            self.assertAlmostEqual(_patch_std(patch), float(patch.std()), places=6)
        self.assertEqual(_patch_std(np.full((13, 13), 7, np.uint8)), 0.0)

    def test_moving_dancer_uses_the_narrow_band_and_keeps_the_depth(self):
        narrow = StereoDepthEngine(baseline_m=PS4_STEREO_BASELINE_M)
        wide = StereoDepthEngine(baseline_m=PS4_STEREO_BASELINE_M)
        wide.NARROW_SEARCH_HALF_PX = 10_000  # never narrower than the whole band: the old search
        for k in range(12):
            left, right = _pair(self.tex, 40 + 2 * k)
            a = narrow.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
            b = wide.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
            self.assertEqual(set(a), set(b))
            for j in a:
                self.assertLess(abs(a[j][2] - b[j][2]), 0.002, (k, j))
        self.assertGreater(narrow.narrow_hits, 100)
        self.assertEqual(wide.narrow_hits + wide.narrow_misses, 0)

    def test_a_jump_outside_the_narrow_band_falls_back_to_the_whole_band(self):
        eng = StereoDepthEngine(baseline_m=PS4_STEREO_BASELINE_M)
        left, right = _pair(self.tex, 40)
        eng.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
        left, right = _pair(self.tex, 75)  # the dancer stepped much closer between two frames
        res = eng.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
        self.assertGreater(eng.narrow_misses, 0)
        fx = eng.calibrator.fx
        expected_z = fx * PS4_STEREO_BASELINE_M / 75.0
        self.assertGreaterEqual(len(res), 10)
        for j, (_x, _y, z, _c) in res.items():
            self.assertLess(abs(z - expected_z), 0.03, j)

    def test_old_prior_is_not_trusted(self):
        eng = StereoDepthEngine(baseline_m=PS4_STEREO_BASELINE_M)
        left, right = _pair(self.tex, 40)
        eng.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
        for key, (d, v, ts) in list(eng._disp_prior_cache.items()):
            eng._disp_prior_cache[key] = (d, v, ts - 1.0)
        eng.narrow_hits = eng.narrow_misses = 0
        eng.triangulate_sparse_joints(left, right, dict(_JOINTS), primary_eye="right")
        self.assertEqual(eng.narrow_hits + eng.narrow_misses, 0, "a 1 s old match uses the whole band")


class TestScalarClamp(unittest.TestCase):
    def test_same_as_numpy_clip(self):
        for mod in (player_reid, calibration):
            for v, lo, hi in ((0.5, 0.0, 1.0), (-3.0, 0.0, 1.0), (7.0, 0.82, 1.42), (np.float32(2.5), 0.5, 3.0)):
                self.assertEqual(mod._clamp(v, lo, hi), float(np.clip(v, lo, hi)))
                self.assertIsInstance(mod._clamp(v, lo, hi), float)
            self.assertTrue(math.isnan(mod._clamp(float("nan"), 0.0, 1.0)))

    def test_no_scalar_numpy_clip_left_in_the_hot_modules(self):
        import inspect

        for mod in (player_reid, calibration):
            src = inspect.getsource(mod).replace(inspect.getsource(mod._clamp), "")
            self.assertNotIn("float(np.clip(", src)


if __name__ == "__main__":
    unittest.main()
