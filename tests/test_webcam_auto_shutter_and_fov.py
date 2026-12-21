"""
Unit tests for Webcam Dynamic Auto-Shutter Re-tuning (`sensor/camera_capture.py`)
and Auto-FOV Lateral Calibration (`skalitz/kinematics/calibration.py`).
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np


def _make_norm(cx: float, sh_w: float, vis: float = 0.95):
    lm = [SimpleNamespace(x=cx, y=0.50, z=0.0, visibility=vis, presence=vis) for _ in range(33)]
    lm[11] = SimpleNamespace(x=cx - 0.5 * sh_w, y=0.35, z=0.0, visibility=vis, presence=vis)
    lm[12] = SimpleNamespace(x=cx + 0.5 * sh_w, y=0.35, z=0.0, visibility=vis, presence=vis)
    lm[23] = SimpleNamespace(x=cx - 0.3 * sh_w, y=0.60, z=0.0, visibility=vis, presence=vis)
    lm[24] = SimpleNamespace(x=cx + 0.3 * sh_w, y=0.60, z=0.0, visibility=vis, presence=vis)
    return lm


class _FakeCap:
    def __init__(self):
        self.props = {}

    def set(self, prop, val):
        self.props[prop] = val
        return True


class TestWebcamDynamicShutterAndAutoFov(unittest.TestCase):
    def _make_cam(self, ev=-7, locked=True):
        from sensor.camera_capture import LatestFrameCamera

        cam = LatestFrameCamera.__new__(LatestFrameCamera)
        cam.is_pscam = False
        cam.is_prewarming = False
        cam.anti_motion_blur = True
        cam.shutter_exposure_ev = -7
        cam._exp_ev = ev
        cam._exposure_locked = locked
        cam._exp_tuning = False
        cam._exp_samples = []
        cam._exp_skip = 0
        cam._exp_first_ev = ev
        cam._exp_first_luma = None
        cam._exp_mon_samples = []
        cam._exp_mon_last_sample_ts = 0.0
        cam._exp_mon_cooldown_until = 0.0
        cam.cap = _FakeCap()
        cam._log_camera_event = lambda *a, **kw: None
        cam._auto_exposure_value = lambda: 0.75
        return cam

    def test_brief_dark_flash_does_not_retrigger_shutter(self):
        cam = self._make_cam(ev=-7, locked=True)
        dark = np.full((64, 64, 3), 20, np.uint8)
        # Only 3 samples (~1.5 s < 3.0 s window) -> must NOT re-trigger
        for i in range(3):
            cam._monitor_exposure(dark, 10.0 + i * 0.6)
        self.assertFalse(cam._exp_tuning)

    def test_sustained_darkness_retriggers_shutter_tuning(self):
        cam = self._make_cam(ev=-7, locked=True)
        dark = np.full((64, 64, 3), 25, np.uint8)
        for i in range(cam.EXPOSURE_MONITOR_WINDOW):
            cam._monitor_exposure(dark, 10.0 + i * 0.6)
        self.assertTrue(cam._exp_tuning)
        self.assertEqual(cam._exp_first_ev, -7)

    def test_sustained_brightening_tightens_shutter_and_respects_cooldown(self):
        cam = self._make_cam(ev=-4, locked=True)
        bright = np.full((64, 64, 3), 180, np.uint8)
        for i in range(cam.EXPOSURE_MONITOR_WINDOW):
            cam._monitor_exposure(bright, 20.0 + i * 0.6)
        # Tightened 1 EV step (-4 -> -5) and set 10 s cooldown
        self.assertEqual(cam._exp_ev, -5)
        self.assertTrue(cam._exposure_locked)
        self.assertGreater(cam._exp_mon_cooldown_until, 25.0)

        # Within cooldown window, additional bright frames must NOT tighten again
        for i in range(cam.EXPOSURE_MONITOR_WINDOW):
            cam._monitor_exposure(bright, 24.0 + i * 0.6)
        self.assertEqual(cam._exp_ev, -5)

    def test_auto_fov_adapts_span_for_narrow_vs_wide_webcams_and_ignores_side_turns(self):
        from skalitz.kinematics.calibration import CameraSpaceXTracker

        # Narrow laptop webcam: shoulders fill 22% of frame -> span ~ 0.38 / 0.22 = 1.73 m
        narrow = CameraSpaceXTracker(cfg={"camera_mode": "webcam"})
        for _ in range(20):
            narrow.update(_make_norm(0.50, 0.22), dt=1 / 30)
        self.assertIsNotNone(narrow._learned_span_x_m)
        self.assertAlmostEqual(narrow._learned_span_x_m, 0.38 / 0.22, delta=0.05)

        # Wide USB webcam: shoulders fill 13% of frame -> span ~ 0.38 / 0.13 = 2.92 m
        wide = CameraSpaceXTracker(cfg={"camera_mode": "webcam"})
        for _ in range(20):
            wide.update(_make_norm(0.50, 0.13), dt=1 / 30)
        self.assertIsNotNone(wide._learned_span_x_m)
        self.assertAlmostEqual(wide._learned_span_x_m, 0.38 / 0.13, delta=0.06)

        # Side-profile turns (apparent shoulder width shrinks by > 25%) must NOT inflate span
        span_before = narrow._learned_span_x_m
        for _ in range(30):
            narrow.update(_make_norm(0.50, 0.10), dt=1 / 30)
        self.assertAlmostEqual(narrow._learned_span_x_m, span_before, delta=0.01)

    def test_auto_fov_skipped_for_ps4_camera(self):
        from skalitz.kinematics.calibration import CameraSpaceXTracker

        ps4 = CameraSpaceXTracker(cfg={"camera_mode": "pscam"})
        for _ in range(20):
            ps4.update(_make_norm(0.50, 0.14), dt=1 / 30, room_z_m=None)
        self.assertIsNone(ps4._learned_span_x_m)


if __name__ == "__main__":
    unittest.main()
