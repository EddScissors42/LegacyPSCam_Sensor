"""
Small Space Assist, checked with synthetic landmarks of a dancer close to the camera. The "network" misbehaves as it
does in practice: wrists outside the image fold back towards the shoulder and cut legs float at random.
"""
from __future__ import annotations

import math
import random
import unittest
from unittest.mock import patch

import numpy as np

from skalitz.engine.player_slot import PlayerSlotState
from skalitz.engine.tracker import PoseTracker
from skalitz.kinematics.calibration import CameraSpaceXTracker
from skalitz.kinematics.small_space import SmallSpaceAssist
from skalitz.overlay import TrackingOverlay

ASPECT = 4.0 / 3.0
NEAR, FAR = (0.85, 0.80), (0.45, 0.50)   # (frame heights per metre, hip height in the image)
FRAME = np.full((480, 640, 3), 90, np.uint8)


class _Lm:
    def __init__(self, x, y, z, c=0.95):
        self.x, self.y, self.z = x, y, z
        self.visibility = self.presence = c


def _arm(sign, up_deg, bend_deg=25.0):
    a, b = math.radians(up_deg), math.radians(up_deg + bend_deg)
    sh = np.array([0.18 * sign, -0.48, 0.0])
    el = sh + 0.27 * np.array([sign * math.sin(a), math.cos(a), 0.0])
    return sh, el, el + 0.25 * np.array([sign * math.sin(b), math.cos(b), 0.0])


def _truth(arms=20.0, squat=0.0):
    """33 world landmarks (x right in the image, y down, z away), hips at the origin."""
    p = np.zeros((33, 3))
    p[:11] = (0.0, -0.62, -0.10)
    p[7], p[8] = (0.07, -0.62, 0.0), (-0.07, -0.62, 0.0)
    h = 0.82 - squat
    bend = math.sqrt(max(0.0, 0.41 ** 2 - (h / 2) ** 2))
    for s, sh, hip in ((1, 11, 23), (-1, 12, 24)):
        p[sh], p[sh + 2], p[sh + 4] = _arm(s, arms)
        u = (p[sh + 4] - p[sh + 2]) / 0.25
        for j in (17, 19, 21):
            p[j + (s < 0)] = p[sh + 4] + 0.09 * u
        p[hip], p[hip + 2], p[hip + 4] = (0.10 * s, 0, 0), (0.10 * s, h / 2, -bend), (0.10 * s, h, 0)
        p[hip + 6], p[hip + 8] = (0.10 * s, h + 0.04, 0.04), (0.11 * s, h + 0.05, -0.12)
    return p


def _seen(p, view, cx=0.5, drop=0.0, rng=None):
    scale, hip_y = view
    world = [_Lm(*q) for q in p]
    norm = [_Lm(cx + q[0] * scale / ASPECT, hip_y + (q[1] + drop) * scale, q[2]) for q in p]
    out = [not (0.0 <= n.x <= 1.0 and 0.0 <= n.y <= 1.0) for n in norm]
    rng = rng or random.Random(0)
    for el, wr, fingers in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
        if out[wr]:
            k, c = rng.uniform(0.15, 0.55), rng.uniform(0.15, 0.48)
            for j in (wr, *fingers):
                q = p[el] + k * (p[el - 2] - p[el])
                world[j] = _Lm(*q, c)
                norm[j] = _Lm(min(0.99, max(0.01, norm[el].x)), min(0.99, max(0.01, norm[el].y)), 0.0, c)
    for j in range(25, 33):
        if norm[j].y > 1.0:
            dy = rng.uniform(-0.25, 0.10)
            world[j].y += dy
            norm[j].y = min(1.02, norm[j].y + dy * scale)
            norm[j].visibility = norm[j].presence = rng.uniform(0.05, 0.75)
    return world, norm


def _slot(enabled):
    return PlayerSlotState(0, 0.75, 1.75, {
        "camera_mode": "webcam", "baseline_z_m": 2.2, "depth_gain": 0.78, "small_space_assist_enabled": enabled,
    })


def _step(slot, world, norm, dt=1 / 30):
    return slot.process_detection(
        world_lm=world, norm_lm=norm, seg_mask_obj=None, frame_bgr=FRAME, frame_left=None, stereo_engine=None,
        stereo_mode="disabled", extract_joints_2d_fn=lambda *a: {}, build_body_mask_fn=lambda *a: None,
        dt_infer=dt, w=640, h=480, segmentation_mode="geometric",
    )


class ArmReach(unittest.TestCase):
    def _raise(self, enabled):
        slot, rng, errors = _slot(enabled), random.Random(4), []
        for i in range(240):
            t = i / 30
            p = _truth(20.0 if t < 3 else 20 + 70 * (1 - math.cos((t - 3) * 2 * math.pi / 2.4)))
            f = _step(slot, *_seen(p, NEAR, rng=rng))
            if t < 3 or NEAR[1] + p[15][1] * NEAR[0] >= 0.0:
                continue
            rel = np.array(f.kinect_joints[6][:2]) - np.array(f.kinect_joints[4][:2])
            errors.append(np.linalg.norm(rel + slot.calibrator.scale * (p[15] - p[11])[:2]))
            self.assertTrue(np.isfinite(np.array(f.kinect_joints)).all())
        self.assertGreater(len(errors), 20)
        return float(np.percentile(errors, 95))

    def test_raised_arm_leaving_the_image_keeps_its_reach(self):
        off, on = self._raise(False), self._raise(True)
        self.assertLess(on, 0.11)
        self.assertLess(on, 0.5 * off)

    def test_hand_hidden_inside_the_image_is_not_invented(self):
        assist = SmallSpaceAssist()
        for i in range(60):
            world, norm = _seen(_truth(20), NEAR)
            if i > 20:
                for j in (15, 17, 19, 21):
                    world[j] = _Lm(0.05, -0.1, 0.15, 0.2)
                    norm[j] = _Lm(0.53, 0.71, 0.0, 0.2)
            w2, n2 = assist.complete(world, norm, ASPECT, 1 / 30)
        self.assertEqual(assist.completed_arms, ())
        self.assertIs(n2[15], norm[15])

    def test_everything_visible_is_returned_untouched(self):
        assist = SmallSpaceAssist()
        for _ in range(60):
            world, norm = _seen(_truth(60), FAR)
            w2, n2 = assist.complete(world, norm, ASPECT, 1 / 30)
        self.assertTrue(all(a is b for a, b in zip(n2, norm, strict=True)))
        self.assertTrue(all(a is b for a, b in zip(w2, world, strict=True)))
        self.assertEqual(assist.notice, "")

    def test_invalid_input_is_survived(self):
        assist = SmallSpaceAssist()
        self.assertEqual(assist.complete(None, None, ASPECT, None), (None, None))
        nan = [_Lm(float("nan"), float("nan"), 0.0) for _ in range(33)]
        self.assertIs(assist.complete(nan, nan, ASPECT, 0.0)[1], nan)


class Legs(unittest.TestCase):
    def test_cut_legs_stand_still(self):
        slot, rng, feet = _slot(True), random.Random(2), []
        for i in range(150):
            f = _step(slot, *_seen(_truth(), NEAR, rng=rng))
            if i > 60:
                feet.append([f.kinect_joints[j][:3] for j in (13, 14, 17, 18)])
        self.assertLess(np.ptp(np.array(feet), axis=0).max(), 0.02)
        self.assertEqual(slot.calibrator.calibration_tier, "flexible_torso")

    def test_squat_bends_the_knees_instead_of_sinking_the_feet(self):
        slot, rng = _slot(True), random.Random(2)
        for i in range(180):
            d = 0.28 * min(1.0, max(0.0, (i - 90) / 30))
            f = _step(slot, *_seen(_truth(squat=d), NEAR, drop=d, rng=rng))
            if i == 80:
                stand = np.array(f.kinect_joints)
        low = np.array(f.kinect_joints)
        self.assertLess(low[0, 1], stand[0, 1] - 0.20)
        self.assertLess(abs(low[14, 1] - stand[14, 1]), 0.08)
        self.assertLess(low[13, 2], low[0, 2] - 0.12)   # knee towards the camera

    def test_full_body_scale_needs_both_legs_for_a_while(self):
        slot = _slot(True)
        for i in range(100):
            f = _step(slot, *_seen(_truth(), FAR))
            if i == 25:
                self.assertEqual(f.calibration_tier, "flexible_torso")
        self.assertEqual(f.calibration_tier, "full_body")


class ModeOptions(unittest.TestCase):
    def test_lateral_boost_leaves_the_middle_alone(self):
        def offset(cam_x, **cfg):
            lm = [_Lm(cam_x, 0.5, 0.0) for _ in range(33)]
            tr = CameraSpaceXTracker(cfg)
            return tr.update(lm, dt=1 / 30, room_z_m=1.75)

        xs = [0.5 - k * 0.01 for k in range(45)]
        on = [offset(x, small_space_assist_enabled=True) for x in xs]
        off = [offset(x) for x in xs]
        self.assertEqual(on[2], 0.0)
        self.assertAlmostEqual(on[4] / off[4], 1.0, delta=0.03)
        self.assertAlmostEqual(on[20] / off[20], 1.40, delta=0.01)
        self.assertTrue(all(b >= a for a, b in zip(on, on[1:], strict=False)))
        self.assertLessEqual(max(on), 1.20)

    def test_depth_gain_falls_only_up_close(self):
        gains = []
        for view in (FAR, NEAR):
            assist = SmallSpaceAssist()
            for _ in range(60):
                assist.complete(*_seen(_truth(), view), ASPECT, 1 / 30)
            gains.append(assist.depth_gain(0.78))
        self.assertAlmostEqual(gains[0], 0.78, places=3)
        self.assertAlmostEqual(gains[1], 0.58, delta=0.02)

    def test_full_frame_and_the_chosen_silhouette(self):
        with patch.object(PoseTracker, "_init_detector", lambda self: None):
            on = PoseTracker(cfg={"small_space_assist_enabled": True, "stage_zone_roi_enabled": True})
            off = PoseTracker(cfg={"stage_zone_roi_enabled": True})
        _, norm = _seen(_truth(), (0.40, 0.50))
        for tracker in (on, off):
            tracker.slots[0].last_norm_landmarks = norm
        self.assertIsNotNone(off._compute_dynamic_body_roi())
        self.assertIsNone(on._compute_dynamic_body_roi())
        self.assertEqual(on._effective_segmentation_mode(), "accurate")   # the player's own silhouette choice

    def test_silhouette_uses_only_what_the_camera_sees(self):
        slot, rng, seen = _slot(True), random.Random(2), []
        original = slot._build_player_mask
        slot._build_player_mask = lambda **kw: (seen.append(kw["norm_lm"]), original(**kw))[1]
        for _ in range(40):
            world, norm = _seen(_truth(170), NEAR, rng=rng)
            _step(slot, world, norm)
        self.assertTrue(slot.small_space.completed_arms)
        self.assertIs(seen[-1], norm)   # not the copy with the completed arms and legs

    def test_notice_near_the_border(self):
        assist = SmallSpaceAssist()
        for _ in range(5):
            assist.complete(*_seen(_truth(170), NEAR), ASPECT, 1 / 30)
        self.assertEqual(assist.notice, "reach")
        assist.complete(*_seen(_truth(), NEAR, cx=0.14), ASPECT, 1 / 30)
        self.assertEqual(assist.notice, "edge")
        for _ in range(30):
            assist.complete(*_seen(_truth(), NEAR), ASPECT, 1 / 30)
        self.assertEqual(assist.notice, "")

    def test_hud_shows_the_notice_only_when_asked(self):
        def hud(notice):
            overlay = TrackingOverlay()
            img = overlay.draw_hud(
                np.zeros((480, 640, 3), np.uint8), "Webcam", True, 30.0, 30.0, True, small_space_notice=notice
            )
            return img[66:106, 16:276].sum()

        self.assertEqual(hud(None), hud(""))
        self.assertGreater(hud("reach"), hud(""))
        self.assertGreater(hud("edge"), hud(""))


if __name__ == "__main__":
    unittest.main()
