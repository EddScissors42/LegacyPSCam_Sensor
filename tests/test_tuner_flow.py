"""
Unit & Offscreen Qt Tests for Skalitz Tuner v2 (`skalitz/kinematics/tuner_flow.py` & `tools/skalitz_tuner.py`).

Validates:
  - Passive stereo wall depth measurement (`estimate_background_wall_z`) outside dilated player mask
  - Step 0: Camera & Angle check (lighting, FPS, overhead headroom, tilt guidance, hand-raise trigger)
  - Step 1: Kinect-style generic Corner (default Left, auto-switches to Right) -> One Foot In Circle
            detection -> Center "Fique aí!" loading lock
  - Step 2: Option 2 Free-Roam 11x7 Paint the Floor -> 10s "AVANÇAR" sticker unlock (no auto-skip!) ->
            raised-arm advance
  - Step 3: Guided Left -> Right side bounds with avatar + smart wall-stop auto-accept
  - Step 4: `finalize()` compatibility with `PlaySpaceResult`, `compute_play_space_score`, and `ConfigManager`
  - Offscreen Qt 6 instantiation & rendering of `SkalitzTunerWindow` across all 5 steps + avatar poses
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from skalitz.kinematics.tuner_flow import (  # noqa: E402
    TunerFlowCalibrator,
    estimate_background_wall_z,
)


def _make_joints(
    *,
    mirror_x: float = 0.50,
    w: int = 640,
    h: int = 400,
    head_y: float = 0.20,
    feet_vis: bool = True,
    foot_l_mirror_x: float | None = None,
    foot_r_mirror_x: float | None = None,
    hand_raised: bool = False,
    sh_w_norm: float = 0.16,
) -> list:
    """Synthesizes 25 Kinect v2 pixel joints in raw (non-mirrored) frame coordinates."""
    raw_x = 1.0 - mirror_x
    cx = raw_x * w
    sh_dx = 0.5 * sh_w_norm * w
    pj = [(0.0, 0.0, 0.0)] * 25
    pj[3] = (cx, head_y * h, 0.95)
    pj[20] = (cx, (head_y + 0.10) * h, 0.95)
    pj[4] = (cx - sh_dx, (head_y + 0.12) * h, 0.95)
    pj[8] = (cx + sh_dx, (head_y + 0.12) * h, 0.95)
    wrist_y = (head_y - 0.08) * h if hand_raised else (head_y + 0.34) * h
    pj[6] = (cx - sh_dx * 1.4, (head_y + 0.34) * h, 0.90)
    pj[10] = (cx + sh_dx * 1.4, wrist_y, 0.92)
    pj[1] = (cx, (head_y + 0.25) * h, 0.95)
    pj[0] = (cx, (head_y + 0.38) * h, 0.95)
    pj[12] = (cx - sh_dx * 0.6, (head_y + 0.40) * h, 0.92)
    pj[16] = (cx + sh_dx * 0.6, (head_y + 0.40) * h, 0.92)
    if feet_vis:
        fl_x = (1.0 - foot_l_mirror_x) * w if foot_l_mirror_x is not None else (cx - sh_dx * 0.6)
        fr_x = (1.0 - foot_r_mirror_x) * w if foot_r_mirror_x is not None else (cx + sh_dx * 0.6)
        pj[13] = (fl_x, 0.72 * h, 0.90)
        pj[17] = (fr_x, 0.72 * h, 0.90)
        pj[14] = (fl_x, 0.87 * h, 0.90)
        pj[18] = (fr_x, 0.87 * h, 0.90)
        pj[15] = (fl_x, 0.91 * h, 0.90)
        pj[19] = (fr_x, 0.91 * h, 0.90)
    return pj


class TestPassiveWallDepth(unittest.TestCase):
    def test_measures_back_wall_ignoring_player_and_floor(self):
        depth = np.full((100, 160), 3.40, dtype=np.float32)
        depth[76:, :] = 1.20
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[45:210, 120:200] = 255
        depth[18:86, 60:100] = 1.90

        wall_z = estimate_background_wall_z(depth, mask, player_z_m=1.90)
        self.assertIsNotNone(wall_z)
        self.assertAlmostEqual(wall_z, 3.40, delta=0.10)

    def test_returns_none_when_depth_invalid(self):
        self.assertIsNone(estimate_background_wall_z(None, None))
        zeros = np.zeros((100, 160), dtype=np.float32)
        self.assertIsNone(estimate_background_wall_z(zeros, None))


class TestTunerFlowStateMachine(unittest.TestCase):
    def test_step0_overhead_tilt_and_hand_raise_trigger(self):
        cal = TunerFlowCalibrator(is_pscam=True)
        info = cal.observe_camera_check(
            dt=0.05,
            tracked=True,
            lighting_luma=110.0,
            camera_fps=59.5,
            pixel_joints=_make_joints(head_y=0.07),
            kinect_joints=None,
            frame_w=640,
            frame_h=400,
            stereo_z_m=2.10,
            floor_y_norm=0.91,
            pitch_deg=-2.0,
            passive_wall_z_m=3.35,
        )
        self.assertFalse(info.overhead_ok)
        self.assertEqual(info.tilt_guidance, "tilt_up")
        self.assertAlmostEqual(info.wall_z_m, 3.35, places=2)

        triggered = False
        for _ in range(30):
            info = cal.observe_camera_check(
                dt=0.05,
                tracked=True,
                lighting_luma=110.0,
                camera_fps=60.0,
                pixel_joints=_make_joints(head_y=0.22, hand_raised=True),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.10,
                floor_y_norm=0.91,
                pitch_deg=-1.0,
                passive_wall_z_m=3.35,
            )
            if info.hand_raise_triggered:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertTrue(info.overhead_ok)
        self.assertEqual(info.tilt_guidance, "ok")

    def test_step1_default_left_switches_right_one_foot_in_and_center_loading(self):
        cal = TunerFlowCalibrator(is_pscam=True)

        # Default avatar corner is LEFT while player stands in center
        info0 = cal.observe_walk_to_center(
            dt=0.05,
            tracked=True,
            lighting_luma=105.0,
            pixel_joints=_make_joints(mirror_x=0.52),
            kinect_joints=None,
            frame_w=640,
            frame_h=400,
            stereo_z_m=2.15,
            floor_y_norm=0.90,
            pitch_deg=-1.5,
            passive_wall_z_m=3.40,
        )
        self.assertEqual(info0.subphase, "go_to_side")
        self.assertEqual(info0.corner_side, "left")

        # Player moves into RIGHT corner -> avatar dynamically switches to RIGHT and locks corner
        hit_corner = False
        for _ in range(20):
            info = cal.observe_walk_to_center(
                dt=0.05,
                tracked=True,
                lighting_luma=105.0,
                pixel_joints=_make_joints(mirror_x=0.78),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.15,
                floor_y_norm=0.90,
                pitch_deg=-1.5,
                passive_wall_z_m=3.40,
            )
            if info.just_hit_corner:
                hit_corner = True
                break
        self.assertTrue(hit_corner)
        self.assertEqual(info.corner_side, "right")

        # Player puts ONE FOOT into the center circle from the right while body stays outside
        info_one_foot = cal.observe_walk_to_center(
            dt=0.05,
            tracked=True,
            lighting_luma=105.0,
            pixel_joints=_make_joints(mirror_x=0.66, foot_l_mirror_x=0.58, foot_r_mirror_x=0.73),
            kinect_joints=None,
            frame_w=640,
            frame_h=400,
            stereo_z_m=2.15,
            floor_y_norm=0.90,
            pitch_deg=-1.5,
            passive_wall_z_m=3.40,
        )
        self.assertEqual(info_one_foot.subphase, "walk_to_center")
        self.assertEqual(info_one_foot.foot_state, "one_foot_right")
        self.assertFalse(info_one_foot.center_loading)

        # Player steps fully into center -> triggers "Fique aí!" loading and completes after 1.5s
        saw_loading = False
        completed = False
        for _ in range(45):
            info = cal.observe_walk_to_center(
                dt=0.05,
                tracked=True,
                lighting_luma=105.0,
                pixel_joints=_make_joints(mirror_x=0.50, foot_l_mirror_x=0.47, foot_r_mirror_x=0.53),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.15,
                floor_y_norm=0.90,
                pitch_deg=-1.5,
                passive_wall_z_m=3.40,
            )
            if info.center_loading:
                saw_loading = True
                self.assertEqual(info.foot_state, "both_in")
                self.assertEqual(info.title, "Fique aí!")
            if info.just_completed:
                completed = True
                break
        self.assertTrue(saw_loading)
        self.assertTrue(completed)
        self.assertAlmostEqual(cal.locked_baseline_z_m, 2.15, delta=0.05)

    def test_step2_paint_floor_10s_sticker_waits_for_raised_arm(self):
        cal = TunerFlowCalibrator(is_pscam=True, paint_duration_s=3.0)
        cal.skip_walk_to_center_using_current(raw_x=0.50, z_m=2.20, floor_y_norm=0.90, pitch_deg=-1.0)
        cal.reset_paint_floor()

        # Walk for 3.5s without raising arm -> sticker must appear at 3.0s, and NOT auto-complete!
        sticker_popped = False
        last = None
        for i in range(70):
            mx = 0.22 if i < 35 else 0.78
            last = cal.observe_paint_floor(
                dt=0.05,
                tracked=True,
                lighting_luma=115.0,
                pixel_joints=_make_joints(mirror_x=mx, hand_raised=False),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.20,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.50,
            )
            if last.just_sticker_appeared:
                sticker_popped = True
        self.assertTrue(sticker_popped)
        self.assertIsNotNone(last)
        self.assertTrue(last.advance_sticker_visible)
        self.assertFalse(last.completed, "Paint Floor must wait for raised arm after sticker appears")

        # Now raise arm for ~1.1s -> completes cleanly!
        completed = False
        for _ in range(30):
            last = cal.observe_paint_floor(
                dt=0.05,
                tracked=True,
                lighting_luma=115.0,
                pixel_joints=_make_joints(mirror_x=0.55, hand_raised=True),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.20,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.50,
            )
            if last.completed:
                completed = True
                break
        self.assertTrue(completed)
        self.assertGreaterEqual(last.painted_tiles, 3)

    def test_step3_side_bounds_left_then_right_and_wall_stop(self):
        cal = TunerFlowCalibrator(is_pscam=True)
        cal.skip_walk_to_center_using_current(raw_x=0.50, z_m=2.20, floor_y_norm=0.90, pitch_deg=-1.0)
        cal.reset_side_bounds()

        # Left side: full reach -> confirms Left and moves to reach_right
        confirmed_left = False
        for _ in range(30):
            si = cal.observe_side_bounds(
                dt=0.05,
                tracked=True,
                lighting_luma=110.0,
                pixel_joints=_make_joints(mirror_x=0.20),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.20,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.45,
            )
            if si.just_confirmed_side:
                confirmed_left = True
                break
        self.assertTrue(confirmed_left)
        self.assertEqual(si.subphase, "reach_right")
        self.assertIsNotNone(si.confirmed_left_x_m)

        # Right side: test wall-stop auto-accept (player stopped at +0.48 m due to bedroom wall)
        completed = False
        saw_wall_stop = False
        for _ in range(45):
            si = cal.observe_side_bounds(
                dt=0.05,
                tracked=True,
                lighting_luma=110.0,
                pixel_joints=_make_joints(mirror_x=0.64),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.20,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.45,
            )
            if si.wall_stop_active:
                saw_wall_stop = True
            if si.just_completed:
                completed = True
                break
        self.assertTrue(saw_wall_stop)
        self.assertTrue(completed)

        outcome = cal.finalize()
        self.assertIsNotNone(outcome.confirmed_left_x_m)
        self.assertIsNotNone(outcome.confirmed_right_x_m)
        self.assertAlmostEqual(outcome.result.empty_room_z_m, 3.45, delta=0.10)
        self.assertTrue(outcome.result.calibrated_via_wizard)


class TestSkalitzTunerQtOffscreen(unittest.TestCase):
    def test_tuner_window_instantiates_and_paints_all_5_steps_offscreen(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from tools.skalitz_tuner import SkalitzTunerWindow, render_hd_tuner_preview_bgr
        from ui.theme import apply_theme_palette, is_dark_mode

        prev_dark = is_dark_mode()
        app = QApplication.instance() or QApplication([])
        win = SkalitzTunerWindow(demo_mode=True, auto_start_camera=False)
        try:
            # Verify HD depth preview renderer directly
            frame = np.full((400, 640, 3), 80, dtype=np.uint8)
            depth = np.full((200, 320), 2.5, dtype=np.float32)
            out_bgr = render_hd_tuner_preview_bgr(frame, depth_m=depth, use_depth_view=True, out_w=640, out_h=400)
            self.assertEqual(out_bgr.shape, (400, 640, 3))

            # Step 0 (Camera)
            self.assertEqual(win.active_step, 0)
            win.repaint()

            # Step 1 (Corner -> One Foot In -> Center Loading)
            win._advance_to_step1(play_sfx=False)
            for mx, fl, fr in ((0.20, 0.18, 0.22), (0.35, 0.28, 0.42), (0.50, 0.47, 0.53)):
                winfo = win._calibrator.observe_walk_to_center(
                    dt=0.35,
                    tracked=True,
                    lighting_luma=110.0,
                    pixel_joints=_make_joints(mirror_x=mx, foot_l_mirror_x=fl, foot_r_mirror_x=fr),
                    kinect_joints=None,
                    frame_w=640,
                    frame_h=400,
                    stereo_z_m=2.10,
                    floor_y_norm=0.90,
                    pitch_deg=-1.0,
                    passive_wall_z_m=3.30,
                )
                win.wtc_stage.set_state(winfo, None)
                win.wtc_stage.repaint()

            # Step 2 (Paint Floor + 10s Sticker visible)
            win._skip_walk_to_center()
            win._calibrator._paint_elapsed = 10.2
            pinfo = win._calibrator.observe_paint_floor(
                dt=0.05,
                tracked=True,
                lighting_luma=110.0,
                pixel_joints=_make_joints(mirror_x=0.35, hand_raised=True),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.10,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.30,
            )
            self.assertTrue(pinfo.advance_sticker_visible)
            win.paint_stage.set_state(
                pinfo,
                win._calibrator.get_paint_grid_snapshot(),
                win._calibrator.get_trail_snapshot(),
                None,
            )
            win.paint_stage.repaint()

            # Step 3 (Left -> Right with avatar)
            win._advance_to_step3_sides(play_sfx=False)
            sinfo = win._calibrator.observe_side_bounds(
                dt=0.05,
                tracked=True,
                lighting_luma=110.0,
                pixel_joints=_make_joints(mirror_x=0.22),
                kinect_joints=None,
                frame_w=640,
                frame_h=400,
                stereo_z_m=2.10,
                floor_y_norm=0.90,
                pitch_deg=-1.0,
                passive_wall_z_m=3.30,
            )
            win.sides_stage.set_state(sinfo, win._calibrator.get_paint_grid_snapshot(), None)
            win.sides_stage.repaint()

            # Step 4 (Summary — clean centered card without top-down map)
            win._finish_to_summary(play_sfx=False)
            self.assertEqual(win.active_step, 4)
            self.assertIsNotNone(win._outcome)
            self.assertFalse(hasattr(win, "floor_map"))
            win.repaint()
            app.processEvents()
        finally:
            win.close()
            apply_theme_palette(prev_dark)


if __name__ == "__main__":
    unittest.main()
