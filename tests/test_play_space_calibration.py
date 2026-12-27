"""
Tests for the 4-Step Play Space Calibration Wizard:
  - Stage 1 (Camera check), Stage 2 (5s Clear Room empty scan), Stage 3 (3s entry gate
    before activating the white beam + Left -> Right -> Front -> Back white squares),
    and Stage 4 (finalize metrics) in skalitz/kinematics/play_space_calibrator.py
  - Extended room_calibration_cache sanitization, persistence & reset in ConfigManager
    (including front_z_m, back_z_m, empty_room_z_m)
  - PlayStation dark-blue -> light-blue depth rendering, ClearRoomStage & PlaySpaceGridStage
    offscreen rendering, and 4-step PlaySpaceWizardPage smoke tests
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sensor.config_manager import ConfigManager
from skalitz.kinematics.play_space_calibrator import (
    DEFAULT_SQUARE_TARGETS,
    PlaySpaceCalibrator,
    build_adaptive_grid_layout,
    compute_play_space_score,
    is_room_calibration_usable,
)


def _make_joints(
    raw_x: float = 0.50,
    z_m: float = 2.10,
    feet_y: float = 0.90,
    sh_w: float = 0.18,
    w: int = 640,
    h: int = 480,
):
    """Builds synthetic Kinect-20 pixel_joints and kinect_joints for unit testing."""
    pj = [(raw_x * w, 0.50 * h, 0.92) for _ in range(25)]
    pj[0] = (raw_x * w, 0.55 * h, 0.95)                  # HIP_CENTER
    pj[20] = (raw_x * w, 0.30 * h, 0.95)                  # SHOULDER_CENTER
    pj[3] = (raw_x * w, 0.16 * h, 0.95)                  # HEAD
    pj[4] = ((raw_x - sh_w * 0.5) * w, 0.30 * h, 0.95)   # SH_L
    pj[8] = ((raw_x + sh_w * 0.5) * w, 0.30 * h, 0.95)   # SH_R
    pj[14] = ((raw_x - 0.04) * w, (feet_y - 0.02) * h, 0.90)
    pj[15] = ((raw_x - 0.04) * w, feet_y * h, 0.90)
    pj[18] = ((raw_x + 0.04) * w, (feet_y - 0.02) * h, 0.90)
    pj[19] = ((raw_x + 0.04) * w, feet_y * h, 0.90)
    world_x = (0.5 - raw_x) * 2.2
    kj = [(world_x, 0.0, z_m, 0.95) for _ in range(25)]
    return pj, kj


_DEV_FLAG = "LEGACYPSCAM_DEV_PLAY_SPACE"
_saved_dev_flag = None


def setUpModule():
    # The guided Play Space Calibration is off in releases; these tests exercise it with the developer switch.
    global _saved_dev_flag
    _saved_dev_flag = os.environ.get(_DEV_FLAG)
    os.environ[_DEV_FLAG] = "1"


def tearDownModule():
    if _saved_dev_flag is None:
        os.environ.pop(_DEV_FLAG, None)
    else:
        os.environ[_DEV_FLAG] = _saved_dev_flag


def _wizard_profile_cfg():
    return {
        "camera_mode": "pscam",
        "camera_index": 1,
        "_room_key": "pscam:1",
        "room_memory_enabled": True,
        "room_calibration_cache": {
            "pscam:1": {
                "pitch_deg": -8.9,
                "floor_y_norm": 0.84,
                "baseline_z_m": 1.78,
                "span_x_m": 2.75,
                "empty_room_z_m": 2.60,
                "body_framing": "full",
                "calibrated_via_wizard": True,
            }
        },
    }


class TestPlaySpaceCalibrationReleaseSwitch(unittest.TestCase):
    """With the release switch off, the Calibration tab, wizard and saved Tuner profile are all inactive."""

    def setUp(self):
        os.environ.pop(_DEV_FLAG, None)

    def tearDown(self):
        os.environ[_DEV_FLAG] = "1"

    def test_release_build_has_the_feature_off(self):
        from skalitz.kinematics import play_space_calibrator as psc

        self.assertFalse(psc.PLAY_SPACE_CALIBRATION_ENABLED)
        self.assertFalse(psc.play_space_calibration_enabled())
        os.environ[_DEV_FLAG] = "1"
        self.assertTrue(psc.play_space_calibration_enabled())

    def test_engine_ignores_a_saved_tuner_profile(self):
        from skalitz.kinematics.calibration import SkeletonCalibrator, resolve_room_calibration_entry

        cfg = _wizard_profile_cfg()
        self.assertFalse(is_room_calibration_usable(cfg["room_calibration_cache"]["pscam:1"]))
        self.assertIsNone(resolve_room_calibration_entry(cfg, require_wizard=True))
        cal = SkeletonCalibrator(cfg=cfg)
        self.assertIsNone(cal.tuner_baseline_z_m)
        self.assertIsNone(cal.room_wall_z_m)
        # The passive room memory that 0.15.0 already had (camera pitch) still applies.
        self.assertAlmostEqual(cal.camera_pitch_deg, -8.9, places=1)

    def test_calibration_tab_and_wizard_are_unreachable(self):
        from unittest import mock

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        from ui import LegacySensorGUI

        win = LegacySensorGUI(auto_discover=False)
        try:
            win.cfg["camera_mode"] = "pscam"
            win._update_video_view_visibility()
            self.assertTrue(win.btn_tab_room_calib.isHidden())
            win._switch_tab("room_calib")
            self.assertNotEqual(getattr(win, "active_tab", ""), "room_calib")
            self.assertIsNone(win.play_space_wizard)
            with mock.patch.object(win, "_ensure_play_space_wizard") as m_ensure:
                win._open_play_space_wizard()
                m_ensure.assert_not_called()
            self.assertIsNone(win.play_space_wizard)
        finally:
            win._quit_requested = True
            win.controller.cleanup()
            win.close()


class TestPlaySpaceCalibrator(unittest.TestCase):
    def test_clear_room_3s_countdown_resets_and_adapts_grid_layout(self):
        # Verify adaptive grid sizing from empty-room depth
        self.assertEqual(build_adaptive_grid_layout(1.90)[:2], (3, 3))
        self.assertEqual(build_adaptive_grid_layout(2.60)[:2], (5, 3))
        self.assertEqual(build_adaptive_grid_layout(3.50)[:2], (5, 4))
        self.assertEqual(build_adaptive_grid_layout(None)[:2], (5, 3))

        cal = PlaySpaceCalibrator(is_pscam=True)
        # Empty room progresses for 1.6s
        for _ in range(8):
            info = cal.observe_clear_room_frame(dt=0.2, tracked=False, empty_depth_median_m=1.95)
        self.assertFalse(info["completed"])
        self.assertTrue(info["room_clear"])
        self.assertAlmostEqual(cal.clear_elapsed, 1.6, places=2)

        # Person steps back in -> timer resets cleanly to 3s
        info = cal.observe_clear_room_frame(dt=0.1, tracked=True, empty_depth_median_m=1.50)
        self.assertFalse(info["room_clear"])
        self.assertEqual(cal.clear_elapsed, 0.0)
        self.assertEqual(info["countdown_int"], 3)

        # Full 3s empty room countdown -> completes and adapts to 3x3 Compact grid!
        ticks = []
        completed_flag = False
        for _ in range(20):
            info = cal.observe_clear_room_frame(dt=0.2, tracked=False, empty_depth_median_m=1.95)
            if info["just_ticked"]:
                ticks.append(info["countdown_int"])
            if info["just_completed"]:
                completed_flag = True
                break
        self.assertTrue(completed_flag)
        self.assertTrue(cal.clear_completed)
        self.assertEqual((cal.grid_cols, cal.grid_rows), (3, 3))
        self.assertIn(3, ticks)
        self.assertIn(1, ticks)

    def test_four_step_entry_gate_and_left_right_front_back_sequence(self):
        self.assertEqual([t.key for t in DEFAULT_SQUARE_TARGETS], ["left", "right", "front", "back"])

        cal = PlaySpaceCalibrator(is_pscam=False)
        # Stage 2: complete 3s clear room (2.65m -> 5x3 Standard grid)
        for _ in range(18):
            cinfo = cal.observe_clear_room_frame(dt=0.2, tracked=False, empty_depth_median_m=2.65)
            if cinfo["completed"]:
                break
        self.assertTrue(cal.clear_completed)
        self.assertEqual((cal.grid_cols, cal.grid_rows), (5, 3))

        # Stage 3 Phase A: 2-second dancer presence gate (beam must remain OFF until 2.0s)
        pj_c, kj_c = _make_joints(raw_x=0.52, z_m=2.15, feet_y=0.91, sh_w=0.16)
        activated = False
        for i in range(14):
            info = cal.observe_square_frame(
                dt=0.2, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_c, kinect_joints=kj_c, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if i < 9:
                self.assertFalse(info["beam_active"])
                self.assertEqual(info["phase"], "entry_wait")
            if info["beam_active"]:
                activated = True
                self.assertTrue(info["just_advanced"])
                self.assertEqual(info["phase"], "squares")
                self.assertEqual(info["target_index"], 0)
                break
        self.assertTrue(activated)
        self.assertAlmostEqual(cal.entry_ref_z_m, 2.03, delta=0.05)
        self.assertAlmostEqual(cal.entry_ref_sh_w, 0.16, places=3)
        self.assertEqual(cal.current_target.key, "left")

        # Stage 3 Phase B - 1: Left (mirror_x=0.31 -> raw_x=0.69), with brief wander-out decay check
        pj_out, kj_out = _make_joints(raw_x=0.50, z_m=2.15, feet_y=0.91, sh_w=0.16)
        pj_l, kj_l = _make_joints(raw_x=0.69, z_m=2.15, feet_y=0.91, sh_w=0.16)
        for _ in range(3):
            cal.observe_square_frame(
                dt=0.2, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_l, kinect_joints=kj_l, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
        prog_before = cal.progress
        self.assertGreater(prog_before, 0.0)
        cal.observe_square_frame(
            dt=0.1, tracked=True, lighting_luma=115.0,
            pixel_joints=pj_out, kinect_joints=kj_out, frame_w=640, frame_h=480, pitch_deg=-2.2,
        )
        self.assertLess(cal.progress, prog_before)
        self.assertGreater(cal.progress, 0.0)

        for _ in range(25):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_l, kinect_joints=kj_l, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["just_advanced"]:
                break
        self.assertEqual(cal.current_target.key, "right")

        # Stage 3 Phase B - 2: Right (mirror_x=0.69 -> raw_x=0.31)
        pj_r, kj_r = _make_joints(raw_x=0.31, z_m=2.15, feet_y=0.91, sh_w=0.16)
        for _ in range(20):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_r, kinect_joints=kj_r, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["just_advanced"]:
                break
        self.assertEqual(cal.current_target.key, "front")

        # Stage 3 Phase B - 3: Front (centered, closer z=1.75 m <= 2.15 - 0.20)
        pj_f, kj_f = _make_joints(raw_x=0.52, z_m=1.75, feet_y=0.93, sh_w=0.19)
        for _ in range(20):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_f, kinect_joints=kj_f, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["just_advanced"]:
                break
        self.assertEqual(cal.current_target.key, "back")

        # Stage 3 Phase B - 4: Back (centered, farther z=2.55 m >= 2.15 + 0.20)
        pj_b, kj_b = _make_joints(raw_x=0.52, z_m=2.55, feet_y=0.88, sh_w=0.14)
        for _ in range(20):
            info = cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=115.0,
                pixel_joints=pj_b, kinect_joints=kj_b, frame_w=640, frame_h=480, pitch_deg=-2.2,
            )
            if info["completed"]:
                break
        self.assertTrue(cal.completed)

        res = cal.finalize()
        self.assertAlmostEqual(res.baseline_z_m, 2.03, delta=0.05)
        self.assertAlmostEqual(res.front_z_m, 1.71, delta=0.05)
        self.assertAlmostEqual(res.back_z_m, 2.32, delta=0.05)
        self.assertAlmostEqual(res.empty_room_z_m, 2.65, places=2)
        self.assertLess(res.front_z_m, res.baseline_z_m)
        self.assertLess(res.baseline_z_m, res.back_z_m)
        self.assertEqual(res.body_framing, "full")
        self.assertAlmostEqual(res.center_x_offset_norm, 0.02, places=3)
        self.assertAlmostEqual(res.span_x_m, 0.39 / 0.16, delta=0.05)
        self.assertAlmostEqual(res.floor_y_norm, 0.91, delta=0.03)
        self.assertAlmostEqual(res.pitch_deg, -2.2, places=1)
        self.assertTrue(res.feet_visible)
        self.assertTrue(res.lighting_ok)
        self.assertEqual(res.play_space_tier, "wide")
        self.assertFalse(res.recommend_small_space)
        self.assertGreater(res.samples_count, 40)

        rep = compute_play_space_score(res)
        self.assertGreaterEqual(rep.score, 85)
        self.assertLessEqual(rep.score, 100)
        self.assertEqual(rep.rating, "Excellent")
        self.assertIn("Ideal", rep.distance_label)
        self.assertIn("Wide", rep.space_label)
        self.assertIn("Full body", rep.camera_label)
        self.assertIn("Well lit", rep.lighting_label)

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

        # First accept bypasses the 3s entry gate; next 4 accept Left, Right, Front, Back
        for _ in range(5):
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

        rep_bad = compute_play_space_score(res)
        self.assertLess(rep_bad.score, 68)
        self.assertIn(rep_bad.rating, ("Fair", "Needs Adjustment"))
        self.assertIn("Small Space Assist", rep_bad.tip)

    def test_sitting_at_desk_webcam_scores_low_not_excellent(self):
        """Sitting face-close to a bright webcam with normalized kinect_joints.z=2.13 must score low."""
        cal = PlaySpaceCalibrator(is_pscam=False)
        w, h = 640, 480
        # Shoulders span 68% of frame, hips/knees/feet off-screen below bottom edge
        pj = [(0.50 * w, 1.35 * h, 0.20) for _ in range(25)]
        pj[0] = (0.50 * w, 1.15 * h, 0.30)       # HIP off-screen
        pj[20] = (0.50 * w, 0.72 * h, 0.95)       # SH_C
        pj[3] = (0.50 * w, 0.32 * h, 0.95)       # HEAD
        pj[4] = (0.16 * w, 0.72 * h, 0.95)       # SH_L (sh_w = 0.68)
        pj[8] = (0.84 * w, 0.72 * h, 0.95)       # SH_R
        # Synthetic Just Dance normalized Z (~2.13 m) that previously fooled the wizard!
        kj = [(0.0, 0.0, 2.13, 0.95) for _ in range(25)]

        for _ in range(5):
            cal.observe_square_frame(
                dt=0.1, tracked=True, lighting_luma=155.0,
                pixel_joints=pj, kinect_joints=kj, frame_w=w, frame_h=h, pitch_deg=0.0,
            )
            cal.accept_current_position()

        res = cal.finalize()
        self.assertLess(res.baseline_z_m, 0.80)
        self.assertLess(res.span_x_m, 0.80)
        self.assertFalse(res.feet_visible)
        self.assertEqual(res.body_framing, "bust")

        rep = compute_play_space_score(res)
        self.assertLessEqual(rep.score, 42)
        self.assertEqual(rep.rating, "Needs Adjustment")
        self.assertIn("Way too close", rep.distance_label)
        self.assertIn("shoulders/head", rep.camera_label)
        self.assertFalse(is_room_calibration_usable(res.to_cache_kwargs()))

    def test_tuner_runtime_integration_in_calibrator_and_x_tracker(self):
        """Verifies Skalitz Tuner cache actively seeds SkeletonCalibrator, wall-gate & CameraSpaceXTracker."""
        from types import SimpleNamespace
        from skalitz.kinematics.calibration import CameraSpaceXTracker, SkeletonCalibrator

        # 1. Valid PS4 Camera Tuner profile -> seeds pitch, stereo_baseline_z & wall-rejection gate
        ps_cfg = {
            "camera_mode": "pscam",
            "camera_index": 1,
            "_room_key": "pscam:1",
            "room_memory_enabled": True,
            "room_calibration_cache": {
                "pscam:1": {
                    "pitch_deg": -8.9,
                    "floor_y_norm": 0.84,
                    "baseline_z_m": 1.78,
                    "center_x_offset_norm": -0.05,
                    "span_x_m": 2.75,
                    "empty_room_z_m": 2.60,
                    "feet_visible": True,
                    "body_framing": "full",
                    "play_space_tier": "standard",
                    "calibrated_via_wizard": True,
                }
            },
        }
        cal = SkeletonCalibrator(cfg=ps_cfg)
        self.assertAlmostEqual(cal.camera_pitch_deg, -8.9, places=1)
        self.assertAlmostEqual(cal.stereo_baseline_z, 1.78, places=2)
        self.assertAlmostEqual(cal.room_wall_z_m, 2.60, places=2)

        # Wall-rejection gate: if most torso joints bleed onto back wall (2.56m >= 2.60-0.12),
        # only true dancer joints (1.82m) drive _track_room_depth!
        cal.uncertainty_fusion = True
        stereo_depths = {
            3: (0.0, 0.4, 1.82, 0.90),   # Head (dancer)
            0: (0.0, 0.0, 2.56, 0.80),   # Hip bleeding onto back wall
            1: (0.0, 0.2, 2.58, 0.80),   # Spine bleeding onto back wall
        }
        cal._track_room_depth(stereo_depths, dt=1.0 / 30.0)
        self.assertLess(cal.stereo_baseline_z, 1.95)

        # 2. Valid Webcam Tuner profile -> centers avatar on center_x_offset_norm & seeds span_x_m
        wb_cfg = {
            "camera_mode": "webcam",
            "camera_index": 0,
            "_room_key": "webcam:0",
            "room_memory_enabled": True,
            "camera_pinhole_unprojection": True,
            "room_calibration_cache": {
                "webcam:0": {
                    "baseline_z_m": 2.05,
                    "center_x_offset_norm": 0.08,
                    "span_x_m": 2.60,
                    "feet_visible": True,
                    "body_framing": "full",
                    "play_space_tier": "wide",
                    "calibrated_via_wizard": True,
                }
            },
        }
        x_tr = CameraSpaceXTracker(cfg=wb_cfg)
        self.assertAlmostEqual(x_tr._room_center_x_offset, 0.08, places=3)
        self.assertAlmostEqual(x_tr._tuner_span_x_m, 2.60, places=2)

        # Standing at calibrated center (cam_x = 0.50 + 0.08 = 0.58) -> dx == 0.0!
        norm_center = [SimpleNamespace(x=0.58, y=0.50, visibility=0.95) for _ in range(33)]
        dx_center = x_tr.update(norm_center, dt=1.0 / 30.0, room_z_m=2.05)
        self.assertAlmostEqual(dx_center, 0.0, places=4)

        # 3. Safety gate: sitting/bust calibration must NOT poison live tracking!
        bad_cfg = {
            "camera_mode": "webcam",
            "camera_index": 0,
            "_room_key": "webcam:0",
            "room_memory_enabled": True,
            "room_calibration_cache": {
                "webcam:0": {
                    "baseline_z_m": 0.65,
                    "center_x_offset_norm": -0.15,
                    "span_x_m": 0.72,
                    "feet_visible": False,
                    "body_framing": "bust",
                    "play_space_tier": "compact",
                    "calibrated_via_wizard": True,
                }
            },
        }
        cal_bad = SkeletonCalibrator(cfg=bad_cfg)
        x_bad = CameraSpaceXTracker(cfg=bad_cfg)
        self.assertIsNone(cal_bad.tuner_baseline_z_m)
        self.assertIsNone(cal_bad.stereo_baseline_z)
        self.assertEqual(x_bad._room_center_x_offset, 0.0)
        self.assertIsNone(x_bad._tuner_span_x_m)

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
                front_z_m=1.65,
                back_z_m=2.50,
                empty_room_z_m=3.35,
                lighting_luma=108.4,
                feet_visible=True,
                play_space_tier="wide",
                calibrated_via_wizard=True,
            )
            self.assertTrue(ok)

            cm2 = ConfigManager(config_path=str(cfg_path))
            entry = cm2.config["room_calibration_cache"]["pscam:1"]
            self.assertAlmostEqual(entry["baseline_z_m"], 2.05, places=3)
            self.assertAlmostEqual(entry["front_z_m"], 1.65, places=3)
            self.assertAlmostEqual(entry["back_z_m"], 2.50, places=3)
            self.assertAlmostEqual(entry["empty_room_z_m"], 3.35, places=3)
            self.assertAlmostEqual(entry["center_x_offset_norm"], 0.015, places=4)
            self.assertAlmostEqual(entry["span_x_m"], 2.55, places=3)
            self.assertEqual(entry["play_space_tier"], "wide")
            self.assertTrue(entry["calibrated_via_wizard"])
            self.assertTrue(entry["feet_visible"])

            # Out-of-bounds values must be ignored by sanitizer
            cm2.config["room_calibration_cache"]["pscam:1"]["baseline_z_m"] = 999.0
            cm2.config["room_calibration_cache"]["pscam:1"]["front_z_m"] = 0.05
            cm2.config["room_calibration_cache"]["pscam:1"]["empty_room_z_m"] = 99.0
            cm2.config["room_calibration_cache"]["pscam:1"]["play_space_tier"] = "invalid_tier"
            cm2.save()
            cm3 = ConfigManager(config_path=str(cfg_path))
            ent3 = cm3.config["room_calibration_cache"]["pscam:1"]
            self.assertNotIn("baseline_z_m", ent3)
            self.assertNotIn("front_z_m", ent3)
            self.assertNotIn("empty_room_z_m", ent3)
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
            play_wizard_audio_cue,
            render_wizard_preview_bgr,
        )

        # Offscreen audio cue must be a safe no-op
        play_wizard_audio_cue("tick")
        play_wizard_audio_cue("ready")
        play_wizard_audio_cue("done")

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
            self.assertEqual(wiz.step_stack.count(), 4)

            # Render Step 2 Clear Room stage
            wiz.clear_room_stage.set_state(
                room_clear=True,
                countdown_int=3,
                progress=0.4,
                hint="Room clear — scanning empty space (3s)...",
                pip_pixmap=None,
            )
            pm_clear = wiz.clear_room_stage.grab()
            self.assertFalse(pm_clear.isNull())

            # Render Step 3 Floor Grid stage before beam activation (3s gate) and after activation
            wiz.grid_stage.set_state(
                title="Step back into the play space.",
                hint="Player detected — hold steady (2s)...",
                step_badge="STEP 3 OF 4  •  WAITING 3 SECONDS",
                beam_active=False,
                target_col=1,
                target_row=1,
                player_nx=0.5,
                player_z_norm=0.5,
                tracked=True,
                in_target=False,
                progress=0.35,
                pip_pixmap=None,
            )
            pm_wait = wiz.grid_stage.grab()
            self.assertFalse(pm_wait.isNull())

            wiz.grid_stage.set_state(
                title="Move to the white square.",
                hint="Take a comfortable step left onto the white square.",
                step_badge="Position 1 of 4  •  Left",
                beam_active=True,
                target_col=1,
                target_row=1,
                player_nx=0.31,
                player_z_norm=0.5,
                tracked=True,
                in_target=True,
                progress=0.65,
                pip_pixmap=None,
            )
            pm_grid = wiz.grid_stage.grab()
            self.assertFalse(pm_grid.isNull())
            wiz.refresh_theme()
        finally:
            wiz.stop_wizard()
            wiz.close()

        # Verify dedicated Calibration tab (stacked_view index 4) & root_stack index 2
        win = LegacySensorGUI(auto_discover=False)
        # ds4 mode below must not open a real DualShock 4 over HID: the assertions only check the tabs
        win.controller.devices.connect_ds4_async = lambda *a, **kw: None
        try:
            self.assertTrue(hasattr(win, "btn_tab_room_calib"))
            self.assertTrue(hasattr(win, "btn_calibrate_room"))
            self.assertTrue(hasattr(win, "btn_reset_room_calib"))
            self.assertTrue(hasattr(win, "lbl_room_score_value"))
            self.assertTrue(hasattr(win, "play_space_wizard"))
            self.assertGreaterEqual(win.root_stack.count(), 3)
            self.assertEqual(win.stacked_view.count(), 5)

            win._set_mode("pscam", animate=False, persist=False)
            self.assertFalse(win.btn_tab_room_calib.isHidden())
            win._switch_tab("room_calib", animate=False)
            self.assertEqual(win.stacked_view.currentIndex(), 4)

            win._set_mode("ds4", animate=False, persist=False)
            self.assertTrue(win.btn_tab_room_calib.isHidden())
        finally:
            win.controller.cleanup()
            win.close()


if __name__ == "__main__":
    unittest.main()
