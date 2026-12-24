"""
Tests for the 3 Skalitz Engine Kinematic Surgeries v2:
  1. Cross-Arm X Trajectory Continuity Resolver (`arm_guards.py`)
  2. Bone-Constrained Frontal Z-Thrust Reconstructor (`skeleton_estimator.py`)
  3. Hand Quaternion Adaptive SLERP + Physiological +/-85 deg Forearm Twist Clamp (`durango_body25.py`)
"""
from __future__ import annotations

import math
import unittest

from skalitz.kinematics.durango_body25 import (
    HandQuaternionSmoother,
    _clamp_forearm_twist,
    _quat_slerp,
    build_durango_body25,
)
from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator


def _make_standing_joints(
    wr_l=(-0.30, 1.05, 1.85),
    wr_r=(0.30, 1.05, 1.85),
    el_l=(-0.28, 1.15, 2.00),
    el_r=(0.28, 1.15, 2.00),
):
    """Builds a clean 25-joint standing Kinect v2 skeleton with custom elbows/wrists."""
    j = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
    j[0] = (0.0, 0.95, 2.00, 0.95)       # HIP_CENTER
    j[1] = (0.0, 1.15, 2.00, 0.95)       # SPINE
    j[20] = (0.0, 1.40, 2.00, 0.95)       # SH_CENTER
    j[3] = (0.0, 1.62, 2.00, 0.95)       # HEAD
    j[4] = (-0.20, 1.38, 2.00, 0.95)     # SH_L
    j[5] = (el_l[0], el_l[1], el_l[2], 0.95)
    j[6] = (wr_l[0], wr_l[1], wr_l[2], 0.95)
    j[7] = (wr_l[0], wr_l[1] - 0.06, wr_l[2] - 0.03, 0.95)
    j[8] = (0.20, 1.38, 2.00, 0.95)      # SH_R
    j[9] = (el_r[0], el_r[1], el_r[2], 0.95)
    j[10] = (wr_r[0], wr_r[1], wr_r[2], 0.95)
    j[11] = (wr_r[0], wr_r[1] - 0.06, wr_r[2] - 0.03, 0.95)
    j[12] = (-0.11, 0.92, 2.00, 0.95)
    j[13] = (-0.11, 0.48, 2.00, 0.95)
    j[14] = (-0.11, 0.06, 2.00, 0.95)
    j[15] = (-0.11, 0.02, 1.92, 0.95)
    j[16] = (0.11, 0.92, 2.00, 0.95)
    j[17] = (0.11, 0.48, 2.00, 0.95)
    j[18] = (0.11, 0.06, 2.00, 0.95)
    j[19] = (0.11, 0.02, 1.92, 0.95)
    return j


class _StubBodyCache:
    def __init__(self, forearm: float = 0.26, upper_arm: float = 0.28):
        self._lens = {"forearm": forearm, "upper_arm": upper_arm}

    def get_bone_length(self, name: str):
        return self._lens.get(name)


class TestArmSurgeriesV2(unittest.TestCase):
    def test_cross_arm_x_trajectory_unswaps_bounce_and_ignores_static_claps(self):
        dt = 1.0 / 30.0
        est = UnifiedSkeletonEstimator(base_alpha=0.75)

        # 1. Establish converging X-crossing velocity: Left wrist moving +X, Right wrist moving -X
        xs = [(-0.32, 0.32), (-0.25, 0.25), (-0.18, 0.18), (-0.11, 0.11)]
        for xl, xr in xs:
            est.apply(_make_standing_joints(wr_l=(xl, 1.10, 1.80), wr_r=(xr, 1.10, 1.80)), dt=dt)

        # Enter crossing apex (sep < 0.16m, elbows still apart at +/-0.28m)
        est.apply(_make_standing_joints(wr_l=(-0.03, 1.10, 1.80), wr_r=(0.03, 1.10, 1.80)), dt=dt)

        # Now inject a classic MediaPipe bounce-swap: Left bounces back to -0.09, Right bounces back to +0.09!
        bounced = _make_standing_joints(wr_l=(-0.09, 1.10, 1.80), wr_r=(0.09, 1.10, 1.80))
        fixed = est._guard_cross_arm_trajectory(bounced, dt)
        self.assertTrue(est._last_cross_unswapped)
        # Left wrist must have passed through to +0.09, Right wrist to -0.09!
        self.assertGreater(fixed[6][0], 0.05)
        self.assertLess(fixed[10][0], -0.05)

        # 2. Static clap (wrists together with ~0 velocity) must NEVER falsely swap
        est2 = UnifiedSkeletonEstimator(base_alpha=0.75)
        for _ in range(5):
            est2.apply(_make_standing_joints(wr_l=(-0.03, 1.10, 1.80), wr_r=(0.03, 1.10, 1.80)), dt=dt)
        still = _make_standing_joints(wr_l=(-0.04, 1.10, 1.80), wr_r=(0.04, 1.10, 1.80))
        out_still = est2._guard_cross_arm_trajectory(still, dt)
        self.assertFalse(est2._last_cross_unswapped)
        self.assertLess(out_still[6][0], 0.0)
        self.assertGreater(out_still[10][0], 0.0)

    def test_bone_constrained_z_thrust_reconstructs_frontal_punch_and_ignores_backward_arm(self):
        cache = _StubBodyCache(forearm=0.26)
        hidden = [0.0] * 25

        # Foreshortened right forearm pointing toward camera (flat_xy = 0.05m << 0.26m, dz = -0.04m)
        j_punch = _make_standing_joints(
            el_r=(0.24, 1.25, 1.95),
            wr_r=(0.27, 1.29, 1.91),   # flat_xy = 0.05m, dz = -0.04m (underestimated by monocular)
        )
        p_mono = [[v[0], v[1], v[2]] for v in j_punch]
        UnifiedSkeletonEstimator._reconstruct_z_thrust(p_mono, cache, hidden, stereo_arm_z_sign=None)
        # Wrist Z must project much closer to the camera (smaller Z) while XY stays identical
        self.assertAlmostEqual(p_mono[10][0], 0.27, places=5)
        self.assertAlmostEqual(p_mono[10][1], 1.29, places=5)
        self.assertLess(p_mono[10][2], 1.82)

        # With stereo confirmation (rel_z = -0.22m), boost should be even stronger than monocular
        p_stereo = [[v[0], v[1], v[2]] for v in j_punch]
        UnifiedSkeletonEstimator._reconstruct_z_thrust(p_stereo, cache, hidden, stereo_arm_z_sign={10: -0.22})
        self.assertLess(p_stereo[10][2], p_mono[10][2])

        # Backward-pointing arm (dz = +0.06m behind elbow) must remain untouched!
        j_back = _make_standing_joints(
            el_r=(0.24, 1.25, 1.95),
            wr_r=(0.26, 1.27, 2.01),
        )
        p_back = [[v[0], v[1], v[2]] for v in j_back]
        UnifiedSkeletonEstimator._reconstruct_z_thrust(p_back, cache, hidden, stereo_arm_z_sign=None)
        self.assertAlmostEqual(p_back[10][2], 2.01, places=5)

    def test_hand_quaternion_slerp_and_forearm_twist_clamp(self):
        # 1. Forearm along +Y, neutral forward -Z; an impossible 160-deg twist must be clamped to <= 85 deg
        forearm_dir = (0.0, 1.0, 0.0)
        neutral_fwd = (0.0, 0.0, -1.0)
        ang_160 = math.radians(160.0)
        wild_palm = (math.sin(ang_160), 0.0, -math.cos(ang_160))
        clamped = _clamp_forearm_twist(wild_palm, forearm_dir, neutral_fwd)
        norm = math.sqrt(sum(c * c for c in clamped))
        self.assertAlmostEqual(norm, 1.0, places=5)
        cos_clamped = max(-1.0, min(1.0, clamped[2] * (-1.0)))
        deg_clamped = math.degrees(math.acos(cos_clamped))
        self.assertAlmostEqual(deg_clamped, 85.0, delta=0.5)

        # Within-range twist (40 deg) passes through untouched
        ang_40 = math.radians(40.0)
        ok_palm = (math.sin(ang_40), 0.0, -math.cos(ang_40))
        out_ok = _clamp_forearm_twist(ok_palm, forearm_dir, neutral_fwd)
        self.assertAlmostEqual(out_ok[0], ok_palm[0], places=5)
        self.assertAlmostEqual(out_ok[2], ok_palm[2], places=5)

        # 2. Shortest-arc SLERP handles antipodal sign flip (q1 == -q0) cleanly
        q0 = (0.0, 0.0, 0.0, 1.0)
        q1_neg = (0.0, 0.0, 0.0, -1.0)
        q_mid = _quat_slerp(q0, q1_neg, 0.5)
        self.assertAlmostEqual(abs(q_mid[3]), 1.0, places=5)

        # 3. HandQuaternionSmoother dampens 1-frame finger rotation jitter on distal joints only
        def _qmul(a, b):
            ax, ay, az, aw = a
            bx, by, bz, bw = b
            return (
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            )

        def _qang_deg(a, b):
            d = abs(sum(u * v for u, v in zip(a, b, strict=True)))
            return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, d))))

        smoother = HandQuaternionSmoother()
        j25 = _make_standing_joints()
        b_base = build_durango_body25(j25, hand_quat_smoother=smoother, dt=1.0 / 30.0)
        q_wr_0 = b_base["orientations"][10]

        # Inject a 12-deg 1-frame finger-landmark jitter on WristRight (joint 10) at 60 FPS
        jitter_rad = math.radians(12.0)
        q_jitter = _qmul(q_wr_0, (0.0, math.sin(jitter_rad * 0.5), 0.0, math.cos(jitter_rad * 0.5)))
        orients_jump = list(b_base["orientations"])
        orients_jump[10] = q_jitter
        sm = smoother.smooth(orients_jump, dt=1.0 / 60.0)
        # Filtered output must absorb < 65% of the 1-frame jitter (not 100% raw snap)
        moved_deg = _qang_deg(q_wr_0, sm[10])
        self.assertGreater(moved_deg, 1.0)
        self.assertLess(moved_deg, 8.0)
        # Non-hand bone (Hip/Spine) must remain 100% untouched
        self.assertEqual(sm[0], orients_jump[0])


if __name__ == "__main__":
    unittest.main()
