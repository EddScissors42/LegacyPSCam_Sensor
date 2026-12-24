"""
PS4 Camera stereo pair order, calibrated optical constants, and room depth filter tests.

The PS4 Camera names its eyes from the point of view of the person facing it: in the frames it delivers, the
scene sits further RIGHT in the "right" eye. The stereo code expects the geometric order ("left" camera =
scene shifted right), so the label has to be mapped first.
"""
from __future__ import annotations

import unittest

import numpy as np

from skalitz.kinematics.calibration import SkeletonCalibrator
from skalitz.vision.stereo_matcher import (
    NOMINAL_FOCAL_AT_1280,
    PS4_STEREO_BASELINE_M,
    StereoDepthEngine,
    geometric_stereo_eye,
)

W, H = 1280, 800


def _ps4_pair(z_m: float, seed: int = 3):
    """(right_eye_bgr, left_eye_mono) as the camera delivers them for a flat textured scene at z_m."""
    rng = np.random.default_rng(seed)
    d = int(round(NOMINAL_FOCAL_AT_1280 * PS4_STEREO_BASELINE_M / z_m))
    tex = rng.integers(0, 256, (H // 4, (W + d) // 4 + 1), dtype=np.uint8)
    scene = np.kron(tex, np.ones((4, 4), np.uint8))[:H]
    left_eye = np.ascontiguousarray(scene[:, d : d + W])      # "left" label: scene shifted left
    right_eye = np.ascontiguousarray(scene[:, :W])            # "right" label: same scene d px further right
    return np.dstack([right_eye] * 3), left_eye


class TestStereoEyeOrder(unittest.TestCase):
    def test_eye_label_maps_to_its_place_in_the_pair(self):
        self.assertEqual(geometric_stereo_eye("right"), "left")
        self.assertEqual(geometric_stereo_eye("left"), "right")
        self.assertEqual(geometric_stereo_eye("right", 180), "right")   # upside down swaps them again
        self.assertEqual(geometric_stereo_eye("left", 180), "left")
        self.assertIsNone(geometric_stereo_eye("right", 90))           # lenses stacked: no pair
        self.assertIsNone(geometric_stereo_eye("left", 270))

    def _triangulate(self, z_m: float, eye_label: str):
        right_bgr, left_mono = _ps4_pair(z_m)
        primary, secondary = (right_bgr, left_mono) if eye_label == "right" else (left_mono, right_bgr[:, :, 1])
        mono_pri = primary[:, :, 1] if primary.ndim == 3 else primary
        eye = geometric_stereo_eye(eye_label)
        # Same order the tracker uses after mapping the label
        rect_l, rect_r = (mono_pri, secondary) if eye == "left" else (secondary, mono_pri)
        joints = {i: (300.0 + 90.0 * i, 400.0, 0.95) for i in range(8)}
        engine = StereoDepthEngine()
        return engine.triangulate_sparse_joints(rect_l, rect_r, joints, primary_eye=eye)

    def test_joint_depth_is_right_with_either_eye_as_primary(self):
        for eye_label in ("right", "left"):
            for z in (1.8, 2.5, 3.2):
                with self.subTest(eye=eye_label, z=z):
                    res = self._triangulate(z, eye_label)
                    self.assertGreaterEqual(len(res), 6)
                    zs = [v[2] for v in res.values()]
                    self.assertAlmostEqual(float(np.median(zs)), z, delta=0.08 * z)

    def test_dense_depth_reaches_the_left_edge(self):
        right_bgr, left_mono = _ps4_pair(2.5)
        engine = StereoDepthEngine()
        engine.calibrator.update_resolution(W, H)
        import cv2

        small_l = cv2.resize(right_bgr[:, :, 1], (160, 100), interpolation=cv2.INTER_AREA)
        small_r = cv2.resize(left_mono, (160, 100), interpolation=cv2.INTER_AREA)
        fx_small = engine.calibrator.fx * 160 / W
        depth = engine._compute_depth_map_from_small(small_l, small_r, fx_small=fx_small, align_to_right=False)
        band = depth[:, :32]   # the disparity range: always empty before the padded border
        self.assertGreater(float((band > 0).mean()), 0.5)
        self.assertAlmostEqual(float(np.median(depth[depth > 0])), 2.5, delta=0.4)

    def test_calibrated_optical_constants_match_3_distance_targets(self):
        self.assertAlmostEqual(NOMINAL_FOCAL_AT_1280, 815.0, places=1)
        self.assertAlmostEqual(PS4_STEREO_BASELINE_M, 0.0804, places=4)
        fb = NOMINAL_FOCAL_AT_1280 * PS4_STEREO_BASELINE_M
        # Measured disparities on CUH-ZEY2 (1280x800) against 200x275mm textured target
        for z_true, disp_meas in ((1.10, 59.0), (1.59, 42.0), (2.29, 29.0)):
            z_est = fb / disp_meas
            self.assertLess(abs(z_est - z_true) / z_true, 0.03)

    def test_room_depth_filter_rejects_plain_shirt_outliers_and_tracks_walk(self):
        cal = SkeletonCalibrator(target_height_m=1.75)
        dt = 1.0 / 30.0
        # 60 frames standing at 2.10 m with periodic violent plain-shirt outliers (3.3 m / 1.2 m)
        standing_zs = []
        for k in range(60):
            if k % 5 == 4:
                depths = {0: (0, 0, 3.30, 0.50), 20: (0, 0, 1.20, 0.45)}
            else:
                depths = {3: (0, 0, 2.10, 0.90), 20: (0, 0, 2.12, 0.70), 4: (0, 0, 2.08, 0.75)}
            cal._track_room_depth(depths, dt)
            standing_zs.append(cal.stereo_baseline_z)
        within_15cm = sum(1 for z in standing_zs if abs(z - 2.10) <= 0.15)
        self.assertGreaterEqual(within_15cm / len(standing_zs), 0.95)

        # Walk forward to 1.55 m: must settle within < 1.0 s (30 frames)
        for _ in range(30):
            depths = {3: (0, 0, 1.55, 0.90), 20: (0, 0, 1.56, 0.75), 4: (0, 0, 1.54, 0.75)}
            cal._track_room_depth(depths, dt)
        self.assertAlmostEqual(cal.stereo_baseline_z, 1.55, delta=0.12)

    def test_texture_gate_rejects_flat_untextured_wall(self):
        rng = np.random.default_rng(11)
        # Blank gray wall with mild camera sensor noise (+/-2 levels)
        wall_l = np.clip(180 + rng.integers(-2, 3, (100, 160)), 0, 255).astype(np.uint8)
        wall_r = np.clip(180 + rng.integers(-2, 3, (100, 160)), 0, 255).astype(np.uint8)
        engine = StereoDepthEngine()
        engine.calibrator.update_resolution(W, H)
        fx_small = engine.calibrator.fx * 160 / W
        depth = engine._compute_depth_map_from_small(wall_l, wall_r, fx_small=fx_small, align_to_right=False)
        self.assertEqual(float((depth > 0).mean()), 0.0)

    def test_temporal_depth_ema_smooths_jitter_and_snaps_on_jump(self):
        engine = StereoDepthEngine()
        d0 = np.full((10, 10), 2.20, dtype=np.float32)
        d1 = np.full((10, 10), 2.30, dtype=np.float32)  # +10 cm jitter (<= 18 cm) -> smoothed
        d2 = np.full((10, 10), 1.50, dtype=np.float32)  # -70 cm real jump (> 18 cm) -> instant snap
        d3 = np.zeros((10, 10), dtype=np.float32)       # invalid pixel -> zero ghosting

        with engine._sgbm_lock:
            out0 = engine._stabilize_depth_map(d0)
            out1 = engine._stabilize_depth_map(d1)
            out2 = engine._stabilize_depth_map(d2)
            out3 = engine._stabilize_depth_map(d3)

        self.assertAlmostEqual(float(out0[5, 5]), 2.20, places=4)
        self.assertAlmostEqual(float(out1[5, 5]), 0.72 * 2.20 + 0.28 * 2.30, places=4)
        self.assertAlmostEqual(float(out2[5, 5]), 1.50, places=4)
        self.assertEqual(float(out3[5, 5]), 0.0)

        engine.reset_calibration()
        self.assertIsNone(engine._depth_ema)


if __name__ == "__main__":
    unittest.main()
