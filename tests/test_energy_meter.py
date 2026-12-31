"""
Unit tests for the 8-articulation `ArticulationEnergyMeter` and the [D] debug overlay EnergyFactor HUD.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from skalitz.kinematics.energy_meter import ARTICULATION_NAMES, ArticulationEnergyMeter
from skalitz.kinematics.energy_scale import LimbEnergyScaler
from skalitz.overlay import TrackingOverlay
from tests.test_skeleton_estimator import _body, _joints, _wave


def _right_arm_wave(t: float, hz: float = 1.2) -> np.ndarray:
    a = math.radians(75) * math.sin(2.0 * math.pi * hz * t)
    up = (0.35 + 0.5 * math.sin(a), -0.6 + 0.4 * math.cos(a), -0.2)
    fore = (math.sin(a), math.cos(a) * 0.6, -0.3)
    return _body(right=(up, fore))


def _squat_cycle(t: float, hz: float = 0.8) -> np.ndarray:
    """Squat cycle that bends both hips and knees while keeping arms relaxed."""
    k = 0.5 * (1.0 - math.cos(2.0 * math.pi * hz * t))  # 0..1
    p = _body(hip=(0.0, 1.0 - 0.30 * k, 2.2))
    # Knees bend forward (-Z) and ankles stay planted at floor height
    for hp, kn, ak, ft in ((12, 13, 14, 15), (16, 17, 18, 19)):
        p[kn] = p[hp] + np.array([0.0, -0.42 * (1.0 - 0.55 * k), -0.28 * k])
        p[ak] = np.array([p[hp, 0], 0.16, 2.20])
        p[ft] = p[ak] + np.array([0.0, -0.03, -0.13])
    return p


class TestArticulationEnergyMeter(unittest.TestCase):
    def test_still_body_stays_near_zero(self):
        meter = ArticulationEnergyMeter()
        for _ in range(60):
            snap = meter.update(_joints(_body()), dt=1.0 / 30.0)
        self.assertEqual(len(snap.per_joint), 8)
        self.assertEqual(len(ARTICULATION_NAMES), 8)
        self.assertLess(snap.energy_factor, 0.01)
        self.assertLess(snap.arms_energy, 0.01)
        self.assertLess(snap.legs_energy, 0.01)

    def test_right_arm_motion_isolates_right_arm_articulations(self):
        meter = ArticulationEnergyMeter()
        for k in range(90):
            snap = meter.update(_joints(_right_arm_wave(k / 30.0)), dt=1.0 / 30.0)
        # SR (idx 2) and ER (idx 3) active; left arm & legs stay near zero
        self.assertGreater(snap.per_joint[2], 0.30)
        self.assertGreater(snap.per_joint[3], 0.30)
        self.assertLess(snap.per_joint[0], 0.05)
        self.assertLess(snap.per_joint[1], 0.05)
        self.assertGreater(snap.arms_energy, 0.25)
        self.assertLess(snap.legs_energy, 0.03)

    def test_squat_drives_hip_and_knee_articulations(self):
        meter = ArticulationEnergyMeter()
        for k in range(90):
            snap = meter.update(_joints(_squat_cycle(k / 30.0)), dt=1.0 / 30.0)
        self.assertGreater(snap.legs_energy, 0.25)
        for leg_idx in (4, 5, 6, 7):
            self.assertGreater(snap.per_joint[leg_idx], 0.15)
        self.assertGreater(snap.legs_energy, 5.0 * max(0.01, snap.arms_energy))

    def test_guessed_legs_do_not_count(self):
        seen, guessed = ArticulationEnergyMeter(), ArticulationEnergyMeter()
        for k in range(90):
            pose = _joints(_squat_cycle(k / 30.0))
            s_seen = seen.update(pose, dt=1.0 / 30.0)
            hidden = [(*j[:3], 0.35) if 12 <= i <= 19 else j for i, j in enumerate(pose)]   # what the body model fills in
            s_guess = guessed.update(hidden, dt=1.0 / 30.0)
        self.assertGreater(s_seen.legs_energy, 0.20)
        self.assertEqual(s_guess.legs_energy, 0.0)

    def test_rigid_translation_and_yaw_do_not_leak_into_energy(self):
        meter = ArticulationEnergyMeter()
        for k in range(90):
            t = k / 30.0
            pose = _body(
                yaw=math.radians(40) * math.sin(2.0 * math.pi * 0.7 * t),
                hip=(0.45 * math.sin(2.0 * math.pi * 0.6 * t), 1.0, 2.2),
            )
            snap = meter.update(_joints(pose), dt=1.0 / 30.0)
        self.assertLess(snap.energy_factor, 0.03)
        self.assertLess(snap.mean_rad_s, 0.15)

    def test_duplicate_60hz_preview_packets_match_30hz_pose_cadence(self):
        """60 Hz preview redrawing a 30 Hz AI skeleton must not halve or oscillate energy."""
        m30 = ArticulationEnergyMeter()
        m60 = ArticulationEnergyMeter()
        t = 10.0
        for k in range(90):
            pose_j = _joints(_wave(k / 30.0, hz=1.0))
            s30 = m30.update(pose_j, now=t)
            m60.update(pose_j, now=t)
            # Duplicate packet 16.67 ms later (before next 30 Hz AI frame arrives)
            s60 = m60.update(pose_j, now=t + 1.0 / 60.0)
            t += 1.0 / 30.0
        self.assertGreater(s30.energy_factor, 0.10)
        self.assertAlmostEqual(s60.energy_factor, s30.energy_factor, delta=0.02)

    def test_energy_scale_reduces_measured_energy_factor(self):
        m_full, m_scaled = ArticulationEnergyMeter(), ArticulationEnergyMeter()
        scaler = LimbEnergyScaler()
        for k in range(120):
            raw = _joints(_right_arm_wave(k / 30.0, hz=1.0))
            scaled = scaler.apply(raw, 1.0 / 30.0, 0.6)
            s_full = m_full.update(raw, dt=1.0 / 30.0)
            s_scaled = m_scaled.update(scaled, dt=1.0 / 30.0)
        # a 1 Hz wave is a fast move: the speed-dependent scale reduces it less than the 0.6 set for slow moves
        self.assertLess(s_scaled.energy_factor, 0.90 * s_full.energy_factor)
        self.assertGreater(s_scaled.energy_factor, 0.35 * s_full.energy_factor)

    def test_debug_overlay_renders_8_articulation_hud_normal_and_pip(self):
        ov = TrackingOverlay(show_hud=True)
        ov.debug_overlay = True
        px = [(320.0, 240.0, 0.95) for _ in range(25)]
        px[6], px[7] = (240.0, 230.0, 0.95), (220.0, 220.0, 0.95)
        px[10], px[11] = (400.0, 230.0, 0.95), (420.0, 220.0, 0.95)

        for pip_mode in (False, True):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            out = ov.draw_spatial_debug(
                frame,
                kinect_joints=_joints(_right_arm_wave(0.25)),
                body_cache_summary={"learning_pct": 100, "a_pose_locked": True, "bones_cm": {"upper_arm": 28, "forearm": 25, "thigh": 42, "calf": 40}},
                pixel_joints=px,
                cpu_usage_pct=22.0,
                ram_usage_mb=210.0,
                cam_fps=60.0,
                track_fps=30.0,
                pip_mode=pip_mode,
            )
            self.assertEqual(out.shape, (480, 640, 3))
            self.assertGreater(int(np.count_nonzero(out)), 0)
            self.assertIsNotNone(ov._dbg_ef_snapshot)


if __name__ == "__main__":
    unittest.main()
