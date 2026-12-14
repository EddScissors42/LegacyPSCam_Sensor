"""
Unit tests for PlayStation 4 Camera hardware & stereo vision enhancements
(OV580 Hardware PTS Cadence Lock and Stereo Depth Foreground Mask).
"""
from __future__ import annotations

import unittest

import numpy as np


class TestPS4CameraEnhancements(unittest.TestCase):
    def test_ps4_hw_pts_cadence_lock_stabilizes_jitter(self):
        from sensor.camera_capture import LatestFrameCamera

        cam = LatestFrameCamera.__new__(LatestFrameCamera)
        cam._pts_prev_raw = None
        cam._pts_ticks_per_sec = None
        cam._pts_locked_ts = None
        cam._pts_cal_samples = []

        # Simulate 48 MHz OV580 clock at 60 FPS (800,000 ticks/frame = 16.667 ms)
        pts = 10_000_000
        host = 100.0
        dt_ideal = 1.0 / 60.0
        ticks_per_frame = 800_000

        # Calibration window (8 frames)
        for _ in range(9):
            cam._apply_hw_pts_cadence_lock(pts, host)
            pts += ticks_per_frame
            host += dt_ideal

        self.assertIsNotNone(cam._pts_ticks_per_sec)
        self.assertAlmostEqual(cam._pts_ticks_per_sec, 48_000_000.0, delta=500_000.0)

        # Inject +7 ms USB scheduling jitter on host clock; hardware PTS delta stays exact 16.667 ms
        t_prev = cam._pts_locked_ts
        t_locked = cam._apply_hw_pts_cadence_lock(pts, host + 0.007)
        effective_dt = t_locked - t_prev
        # PLL rejects >90% of the +7 ms host jitter
        self.assertLess(abs(effective_dt - dt_ideal), 0.001)

    def test_stereo_depth_foreground_mask_retro_pixelated_fallback(self):
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        # Synthetic 160x100 stereo depth map with dancer at 2.0 m in center and wall at 4.0 m
        depth = np.full((100, 160), 4.0, dtype=np.float32)
        depth[20:85, 55:105] = 2.0
        eng._bg_depth_cache = depth

        mask_pix = eng.extract_depth_foreground_mask(
            target_w=320,
            target_h=240,
            ref_z_m=2.0,
            pixelated_grid=(80, 60),
        )
        self.assertIsNotNone(mask_pix)
        self.assertEqual(mask_pix.shape, (240, 320))
        self.assertGreater(int(np.count_nonzero(mask_pix)), 5000)
        # Pure 4x4 retro pixel blocks
        blocks = mask_pix.reshape(60, 4, 80, 4)
        self.assertTrue(np.all(blocks == blocks[:, :1, :, :1]))


if __name__ == "__main__":
    unittest.main()
