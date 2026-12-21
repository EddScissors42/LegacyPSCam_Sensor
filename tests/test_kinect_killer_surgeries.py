"""
Regression & physics tests for the 5 "Kinect Killer" precision surgeries:
  1. Rigid-Arc Angular Phase-Lead Projection in `AdaptiveSmoother` (no radial overshoot on circular arm swings).
  2. Anti-Motion-Blur Shutter Lock (default ON in ConfigManager + Qt 6 Video toggle + safe PS4 USB call).
  3. 3D Spin Continuity Solver (`_enforce_3d_spin_continuity` un-flips 180-deg MediaPipe shoulder inversions).
  4. 2nd-order `TimestampPLL` (cuts synthetic ±4 ms jitter by >80%, preserves integer frame drops & monotonicity).
  5. 9.81 m/s^2 Ballistic Jump Physics in `CameraSpaceYTracker` (reduces apex phase lag vs pure EMA).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from sensor.camera_capture import TimestampPLL
from sensor.config_manager import ConfigManager
from sensor.ps4_backend.usb_device import PS4UsbDevice
from skalitz.kinematics.calibration import CameraSpaceYTracker
from skalitz.kinematics.pose_filters import AdaptiveSmoother


def _make_kinect20_pose(elbow_r, wrist_r, hand_r, sh_l=(-0.18, 0.42, 2.0), sh_r=(0.18, 0.42, 2.0)):
    joints = [(0.0, 0.0, 2.0, 0.95) for _ in range(20)]
    joints[0] = (0.0, 0.0, 2.0, 0.95)
    joints[1] = (0.0, 0.22, 2.0, 0.95)
    joints[2] = (0.0, 0.42, 2.0, 0.95)
    joints[3] = (0.0, 0.62, 2.0, 0.95)
    joints[4] = (*sh_l, 0.95)
    joints[5] = (sh_l[0] - 0.20, sh_l[1] - 0.15, sh_l[2], 0.95)
    joints[6] = (sh_l[0] - 0.35, sh_l[1] - 0.25, sh_l[2], 0.95)
    joints[7] = (sh_l[0] - 0.42, sh_l[1] - 0.28, sh_l[2], 0.95)
    joints[8] = (*sh_r, 0.95)
    joints[9] = (*elbow_r, 0.95)
    joints[10] = (*wrist_r, 0.95)
    joints[11] = (*hand_r, 0.95)
    return joints


def _make_norm_pose_y(hip_y: float, ankle_y: float):
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    lms[11] = SimpleNamespace(x=0.45, y=hip_y - 0.22, z=0.0, visibility=0.95, presence=0.95)
    lms[12] = SimpleNamespace(x=0.55, y=hip_y - 0.22, z=0.0, visibility=0.95, presence=0.95)
    lms[23] = SimpleNamespace(x=0.47, y=hip_y, z=0.0, visibility=0.95, presence=0.95)
    lms[24] = SimpleNamespace(x=0.53, y=hip_y, z=0.0, visibility=0.95, presence=0.95)
    lms[27] = SimpleNamespace(x=0.47, y=ankle_y, z=0.0, visibility=0.95, presence=0.95)
    lms[28] = SimpleNamespace(x=0.53, y=ankle_y, z=0.0, visibility=0.95, presence=0.95)
    return lms


class TestKinectKillerSurgeries(unittest.TestCase):
    def test_rigid_arc_angular_lead_prevents_radial_bone_overshoot(self):
        sm = AdaptiveSmoother(base_alpha=0.75, latency_lead_ms=18.0)
        dt = 1.0 / 60.0
        forearm_len = 0.26
        hand_len = 0.09
        el = (0.38, 0.30, 2.0)

        max_stretch_ratio = 0.0
        for step in range(25):
            # Fast circular forearm whip around fixed elbow at 6.5 rad/s
            theta = step * 6.5 * dt
            wr = (el[0] + forearm_len * math.cos(theta), el[1] + forearm_len * math.sin(theta), 2.0)
            hd = (el[0] + (forearm_len + hand_len) * math.cos(theta), el[1] + (forearm_len + hand_len) * math.sin(theta), 2.0)
            pose = _make_kinect20_pose(el, wr, hd)
            out = sm.apply(pose, dt=dt, learned_forearm_length=forearm_len, learned_hand_length=hand_len, measured_latency_ms=22.0)
            if step >= 6:
                d_ef = math.sqrt(
                    (out[10][0] - out[9][0]) ** 2
                    + (out[10][1] - out[9][1]) ** 2
                    + (out[10][2] - out[9][2]) ** 2
                )
                max_stretch_ratio = max(max_stretch_ratio, d_ef / forearm_len)

        # With Rigid-Arc Angular Lead Projection, forearm must not stretch centrifugally beyond ~3%
        self.assertLessEqual(max_stretch_ratio, 1.035)

    def test_3d_spin_continuity_unflips_spurious_180_degree_inversion(self):
        sm = AdaptiveSmoother(base_alpha=0.75)
        dt = 1.0 / 60.0
        # Establish smooth clockwise rotation (yaw advancing steadily)
        for step in range(10):
            ang = step * 0.08
            sh_l = (-0.18 * math.cos(ang), 0.42, 2.0 - 0.18 * math.sin(ang))
            sh_r = (0.18 * math.cos(ang), 0.42, 2.0 + 0.18 * math.sin(ang))
            pose = _make_kinect20_pose(
                (sh_r[0] + 0.15, 0.28, sh_r[2]),
                (sh_r[0] + 0.28, 0.18, sh_r[2]),
                (sh_r[0] + 0.34, 0.14, sh_r[2]),
                sh_l=sh_l,
                sh_r=sh_r,
            )
            sm.apply(pose, dt=dt)

        # Inject a spurious 1-frame 180-deg MediaPipe L<->R flip on shoulders & arms
        ang_next = 10 * 0.08
        sh_l_true = (-0.18 * math.cos(ang_next), 0.42, 2.0 - 0.18 * math.sin(ang_next))
        sh_r_true = (0.18 * math.cos(ang_next), 0.42, 2.0 + 0.18 * math.sin(ang_next))
        # Intentionally pass swapped shoulders (sh_r_true in left slot, sh_l_true in right slot)
        flipped_pose = _make_kinect20_pose(
            (sh_l_true[0] - 0.15, 0.28, sh_l_true[2]),
            (sh_l_true[0] - 0.28, 0.18, sh_l_true[2]),
            (sh_l_true[0] - 0.34, 0.14, sh_l_true[2]),
            sh_l=sh_r_true,
            sh_r=sh_l_true,
        )
        out = sm.apply(flipped_pose, dt=dt)
        self.assertTrue(getattr(sm, "_last_spin_unflipped", False))
        # Right shoulder must remain on the positive X side (not teleported to negative X!)
        self.assertGreater(out[8][0], 0.05)

    def test_timestamp_pll_removes_jitter_and_preserves_frame_drops(self):
        pll = TimestampPLL(nominal_fps=60.0)
        rng = np.random.default_rng(123)
        t_nom = 1.0 / 60.0
        raw_ts_list = []
        pll_ts_list = []

        t_ideal = 10.0
        for i in range(120):
            # Inject 2 real single-frame drops at i=50 and i=90
            step_mult = 2 if i in (50, 90) else 1
            t_ideal += step_mult * t_nom
            jitter = float(rng.uniform(-0.004, 0.004))
            raw_t = t_ideal + jitter
            out_t = pll.update(raw_t)
            raw_ts_list.append(raw_t)
            pll_ts_list.append(out_t)

        # Strict monotonicity
        for k in range(1, len(pll_ts_list)):
            self.assertGreater(pll_ts_list[k], pll_ts_list[k - 1])

        # Steady-state dt jitter standard deviation (excluding drop frames) must drop by > 80%
        raw_dts = [raw_ts_list[k] - raw_ts_list[k - 1] for k in range(25, 120) if k not in (50, 51, 90, 91)]
        pll_dts = [pll_ts_list[k] - pll_ts_list[k - 1] for k in range(25, 120) if k not in (50, 51, 90, 91)]
        self.assertLess(float(np.std(pll_dts)), float(np.std(raw_dts)) * 0.20)

        # Frame drop at k=50 and k=90 must preserve ~2 * t_nom (33.3 ms)
        self.assertAlmostEqual(pll_ts_list[50] - pll_ts_list[49], 2.0 * t_nom, delta=0.0025)
        self.assertAlmostEqual(pll_ts_list[90] - pll_ts_list[89], 2.0 * t_nom, delta=0.0025)

    def test_ballistic_jump_physics_tracks_apex_faster_than_pure_ema(self):
        tr_ballistic = CameraSpaceYTracker({"ballistic_jump_physics": True, "floor_plane_lock_enabled": True})
        tr_plain = CameraSpaceYTracker({"ballistic_jump_physics": False, "floor_plane_lock_enabled": True})
        dt = 1.0 / 60.0
        floor_y = 0.88
        base_hip_y = 0.56

        # Warm up baseline standing on floor
        for _ in range(5):
            norm_stand = _make_norm_pose_y(base_hip_y, floor_y)
            tr_ballistic.update(norm_stand, dt=dt, room_z_m=2.2, floor_y_norm=floor_y)
            tr_plain.update(norm_stand, dt=dt, room_z_m=2.2, floor_y_norm=floor_y)

        # Simulate realistic upward jump parabola: v0 = 2.4 m/s, g = 9.81 m/s^2 (apex at t ~ 0.245s, h ~ 0.29m)
        v0 = 2.4
        g = 9.81
        max_b = 0.0
        max_p = 0.0
        for step in range(1, 32):
            t_j = step * dt
            h_m = max(0.0, v0 * t_j - 0.5 * g * t_j * t_j)
            # ~0.44 norm per meter at 2.2m
            d_norm = h_m * 0.44
            norm_j = _make_norm_pose_y(base_hip_y - d_norm, floor_y - d_norm)
            yb = tr_ballistic.update(norm_j, dt=dt, room_z_m=2.2, floor_y_norm=floor_y)
            yp = tr_plain.update(norm_j, dt=dt, room_z_m=2.2, floor_y_norm=floor_y)
            max_b = max(max_b, yb)
            max_p = max(max_p, yp)

        # Ballistic jump predictor reaches higher/earlier apex without lag
        self.assertGreater(max_b, max_p)
        # Clean landing resets airborne ballistic state
        for _ in range(5):
            norm_land = _make_norm_pose_y(base_hip_y, floor_y)
            tr_ballistic.update(norm_land, dt=dt, room_z_m=2.2, floor_y_norm=floor_y)
        self.assertFalse(tr_ballistic._was_airborne)

    def test_anti_motion_blur_default_on_config_ui_and_ps4_safe_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(cfg_path))
            self.assertTrue(cm.config["anti_motion_blur_enabled"])
            cm.config["anti_motion_blur_enabled"] = False
            cm.save()
            cm2 = ConfigManager(config_path=str(cfg_path))
            self.assertFalse(cm2.config["anti_motion_blur_enabled"])

        # PS4UsbDevice.set_anti_motion_blur must fail cleanly (False) when device is closed
        dev = PS4UsbDevice()
        self.assertFalse(dev.set_anti_motion_blur(True))

        # Qt 6 Video page toggle defaults to True and persists toggles
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI

        _ = QApplication.instance() or QApplication([])
        win = LegacySensorGUI()
        try:
            self.assertTrue(hasattr(win, "chk_anti_motion_blur"))
            win.chk_anti_motion_blur.setChecked(False)
            self.assertFalse(win.cfg["anti_motion_blur_enabled"])
            win.chk_anti_motion_blur.setChecked(True)
            self.assertTrue(win.cfg["anti_motion_blur_enabled"])

            # Hidden on PlayStation Camera mode, visible on Webcam mode
            win.cfg["camera_mode"] = "pscam"
            win._update_video_view_visibility()
            self.assertTrue(win.row_shutter.isHidden())
            win.cfg["camera_mode"] = "webcam"
            win._update_video_view_visibility()
            self.assertFalse(win.row_shutter.isHidden())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
