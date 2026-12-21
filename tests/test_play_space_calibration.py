"""
Tests for the Play Space Calibration Wizard:
  - Pure math & 3-square state machine in skalitz/kinematics/play_space_calibrator.py
  - Extended room_calibration_cache sanitization, persistence & reset in ConfigManager
  - PlayStation dark-blue -> light-blue depth rendering & Qt 6 offscreen wizard/grid smoke tests
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sensor.config_manager import ConfigManager
from skalitz.kinematics.play_space_calibrator import PlaySpaceCalibrator


def _make_joints(raw_x: float = 0.50, z_m: float = 2.10, feet_y: float = 0.90, sh_w: float = 0.18, w: int = 640, h: int = 480):
    """Builds synthetic Kinect-20 pixel_joints and kinect_joints for unit testing."""
    pj = [(raw_x * w, 0.50 * h, 0.92) for _ in range(20)]
    pj[0] = (raw_x * w, 0.55 * h, 0.95)                  # HIP_CENTER
    pj[2] = (raw_x * w, 0.30 * h, 0.95)                  # SHOULDER_CENTER
    pj[3] = (raw_x * w, 0.16 * h, 0.95)                  # HEAD
    pj[4] = ((raw_x - sh_w * 0.5) * w, 0.30 * h, 0.95)   # SH_L
    pj[8] = ((raw_x + sh_w * 0.5) * w, 0.30 * h, 0.95)   # SH_R
    pj[14] = ((raw_x - 0.04) * w, (feet_y - 0.02) * h, 0.90)
    pj[15] = ((raw_x - 0.04) * w, feet_y * h, 0.90)
    pj[18] = ((raw_x + 0.04) * w, (feet_y - 0.02) * h, 0.90)
    pj[19] = ((raw_x + 0.04) * w, feet_y * h, 0.90)
    world_x = (0.5 - raw_x) * 2.2
    kj = [(world_x, 0.0, z_m, 0.95) for _ in range(20)]
    return pj, kj


class TestPlaySpaceCalibrator(unittest.TestCase):
    def test_three_square_sequence_and_finalize_metrics(self):
        cal = PlaySpaceCalibrator(is_pscam=False)
        # Step 1: Center (mirror_x=0.50 -> raw_x=0.50, slight offset raw_x=0.52 -> mirror_x=0.48 within tol)
        pj_c, kj_c = _make_joints(raw_x=0.52, z_m=2.15, feet_y=0.91, sh_w=0.16)
        for _ in range(20):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_c, kinect_joints=kj_c, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["just_advanced"]:
                break
        self.assertEqual(cal.current_target.key, "left")

        # Step 2: Left (mirror_x=0.31 -> raw_x=0.69); briefly wander out to verify gentle decay
        pj_out, kj_out = _make_joints(raw_x=0.50, z_m=2.15, feet_y=0.91)
        pj_l, kj_l = _make_joints(raw_x=0.69, z_m=2.15, feet_y=0.91)
        cal.observe_square_frame(
            dt=0.5, tracked=True, lighting_luma=115.0,
            pixel_joints=pj_l, kinect_joints=kj_l, frame_w=640, frame_h=480, pitch_deg=-2.2,
        )
        prog_before = cal.progress
        self.assertGreater(prog_before, 0.0)
        cal.observe_square_frame(
            dt=0.1, tracked=True, lighting_luma=115.0,
            pixel_joints=pj_out, kinect_joints=kj_out, frame_w=640, frame_h=480, pitch_deg=-2.2,
        )
        self.assertLess(cal.progress, prog_before)
        self.assertGreater(cal.progress, 0.0)  # gentle decay, not instant wipe

        for _ in range(25):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_l, kinect_joints=kj_l, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["just_advanced"]:
                break
        self.assertEqual(cal.current_target.key, "right")

        # Step 3: Right (mirror_x=0.69 -> raw_x=0.31)
        pj_r, kj_r = _make_joints(raw_x=0.31, z_m=2.15, feet_y=0.91)
        for _ in range(20):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_r, kinect_joints=kj_r, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["completed"]:
                break
        self.assertTrue(cal.completed)

        res = cal.finalize()
        self.assertAlmostEqual(res.baseline_z_m, 2.15, places=2)
        self.assertAlmostEqual(res.center_x_offset_norm, 0.02, places=3)
        self.assertAlmostEqual(res.span_x_m, 0.39 / 0.16, delta=0.05)
        self.assertAlmostEqual(res.floor_y_norm, 0.91, places=2)
        self.assertAlmostEqual(res.pitch_deg, -2.2, places=1)
        self.assertTrue(res.feet_visible)
        self.assertTrue(res.lighting_ok)
        self.assertEqual(res.play_space_tier, "wide")
        self.assertFalse(res.recommend_small_space)
        self.assertGreater(res.samples_count, 20)

    def test_compact_room_and_manual_accept_fallback(self):
        cal = PlaySpaceCalibrator(is_pscam=True)
        # Close standing distance (1.35 m) with cropped feet (feet_y=0.995 -> not visible)
        pj, kj = _make_joints(raw_x=0.50, z_m=1.35, feet_y=0.995, sh_w=0.28)
        status = cal.observe_check_frame(
            tracked=True, lighting_luma=38.0, pixel_joints=pj, kinect_joints=kj,
            frame_w=640, frame_h=480, stereo_z_m=1.35, pitch_deg=1.5,
        )
        self.assertTrue(status.compact_hint)
        self.assertFalse(status.lighting_ok)
        self.assertFalse(status.feet_visible)

        # Feed one sample and use manual accept across all 3 targets (narrow room)
        for _ in range(3):
            cal.observe_square_frame(
                dt=0.05, tracked=True, lighting_luma=38.0, pixel_joints=pj, kinect_joints=kj,
                frame_w=640, frame_h=480, stereo_z_m=1.35, pitch_deg=1.5,
            )
            cal.accept_current_position()

        self.assertTrue(cal.completed)
        res = cal.finalize()
        self.assertEqual(res.play_space_tier, "compact")
        self.assertTrue(res.recommend_small_space)
        self.assertIsNone(res.floor_y_norm)
        self.assertFalse(res.lighting_ok)

    def test_config_manager_persists_sanitizes_and_clears_wizard_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(cfg_path))
            ok = cm.update_room_calibration(
                "pscam:1",
                pitch_deg=-1.85,
                floor_y_norm=0.92,
                baseline_z_m=2.05,
                center_x_offset_norm=0.015,
                span_x_m=2.55,
                lighting_luma=108.4,
                feet_visible=True,
                play_space_tier="wide",
                calibrated_via_wizard=True,
            )
            self.assertTrue(ok)

            cm2 = ConfigManager(config_path=str(cfg_path))
            entry = cm2.config["room_calibration_cache"]["pscam:1"]
            self.assertAlmostEqual(entry["baseline_z_m"], 2.05, places=3)
            self.assertAlmostEqual(entry["center_x_offset_norm"], 0.015, places=4)
            self.assertAlmostEqual(entry["span_x_m"], 2.55, places=3)
            self.assertEqual(entry["play_space_tier"], "wide")
            self.assertTrue(entry["calibrated_via_wizard"])
            self.assertTrue(entry["feet_visible"])

            # Out-of-bounds values must be ignored by sanitizer
            cm2.config["room_calibration_cache"]["pscam:1"]["baseline_z_m"] = 999.0
            cm2.config["room_calibration_cache"]["pscam:1"]["play_space_tier"] = "invalid_tier"
            cm2.save()
            cm3 = ConfigManager(config_path=str(cfg_path))
            ent3 = cm3.config["room_calibration_cache"]["pscam:1"]
            self.assertNotIn("baseline_z_m", ent3)
            self.assertNotIn("play_space_tier", ent3)

            self.assertTrue(cm3.clear_room_calibration("pscam:1"))
            cm4 = ConfigManager(config_path=str(cfg_path))
            self.assertNotIn("pscam:1", cm4.config["room_calibration_cache"])

    def test_ps_blue_depth_palette_and_qt_wizard_offscreen(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI
        from ui.play_space_wizard import (
            PlaySpaceWizardPage,
            colorize_depth_ps_blue,
            render_wizard_preview_bgr,
        )

        # PlayStation dark-blue -> light-blue depth LUT check (BGR: B > R on valid depth)
        depth = np.zeros((40, 60), dtype=np.float32)
        depth[10:30, 10:30] = 3.2   # far -> darker blue
        depth[10:30, 30:50] = 1.1   # near -> brighter light blue
        bgr = colorize_depth_ps_blue(depth)
        self.assertEqual(bgr.shape, (40, 60, 3))
        far_px = bgr[20, 20].astype(int)
        near_px = bgr[20, 40].astype(int)
        self.assertGreater(near_px.sum(), far_px.sum())
        self.assertGreater(near_px[0], near_px[2])  # Blue channel > Red channel

        frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        pv = render_wizard_preview_bgr(frame, depth_m=depth, use_depth_view=True, floor_y_norm=0.90)
        self.assertEqual(pv.shape, (400, 640, 3))

        _ = QApplication.instance() or QApplication([])
        wiz = PlaySpaceWizardPage()
        try:
            wiz.resize(960, 620)
            wiz.grid_stage.set_state(
                title="Move to the white square.",
                hint="Stand naturally in the middle of your play space.",
                step_badge="Position 1 of 3 • Center",
                target_col=2,
                target_row=1,
                player_nx=0.5,
                player_z_m=2.0,
                tracked=True,
                in_target=True,
                progress=0.65,
                pip_pixmap=None,
            )
            pm = wiz.grid_stage.grab()
            self.assertFalse(pm.isNull())
            wiz.refresh_theme()
        finally:
            wiz.stop_wizard()
            wiz.close()

        # Verify Tracking page wires Play Space Calibration controls and root_stack index 2
        win = LegacySensorGUI(auto_discover=False)
        try:
            self.assertTrue(hasattr(win, "btn_calibrate_room"))
            self.assertTrue(hasattr(win, "btn_reset_room_calib"))
            self.assertTrue(hasattr(win, "play_space_wizard"))
            self.assertGreaterEqual(win.root_stack.count(), 3)
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
