"""
Modular unit tests for tracking math, gesture state machine, and Re-ID subsystem:
- AdaptiveSmoother continuous-time dt compensation across 30 / 60 / 120 FPS (3D & 2D)
- ArmRaiseGestureDetector 2P timer isolation (P1 -> P2 switch resets timer) & consistent `hand_pos`
- sensor.player_reid plausibility filtering, NMS duplicate suppression, and player_slot re-exports
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skalitz.kinematics.pose_filters import AdaptiveSmoother
from skalitz.vision.gesture_detector import ArmRaiseGestureDetector
from skalitz.vision import player_reid
from skalitz.engine import player_slot


class _LM:
    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 0.95, presence: float = 0.95):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence


def _make_standing_pose(cx: float = 0.5) -> list:
    lms = [_LM(cx, 0.50, 0.0) for _ in range(33)]
    lms[0] = _LM(cx, 0.20)             # NOSE
    lms[11] = _LM(cx + 0.08, 0.34)     # LEFT_SHOULDER
    lms[12] = _LM(cx - 0.08, 0.34)     # RIGHT_SHOULDER
    lms[13] = _LM(cx + 0.12, 0.48)     # LEFT_ELBOW
    lms[14] = _LM(cx - 0.12, 0.48)     # RIGHT_ELBOW
    lms[15] = _LM(cx + 0.14, 0.60)     # LEFT_WRIST
    lms[16] = _LM(cx - 0.14, 0.60)     # RIGHT_WRIST
    lms[23] = _LM(cx + 0.06, 0.58)     # LEFT_HIP
    lms[24] = _LM(cx - 0.06, 0.58)     # RIGHT_HIP
    lms[25] = _LM(cx + 0.06, 0.74)     # LEFT_KNEE
    lms[26] = _LM(cx - 0.06, 0.74)     # RIGHT_KNEE
    lms[27] = _LM(cx + 0.06, 0.90)     # LEFT_ANKLE
    lms[28] = _LM(cx - 0.06, 0.90)     # RIGHT_ANKLE
    return lms


class TestTrackingMath(unittest.TestCase):
    def test_adaptive_smoother_dt_time_constant_30_60_120fps(self):
        origin = [(0.0, 0.0, 2.0, 1.0)] * 20
        target = [(0.002, 0.0, 2.0, 1.0)] * 20

        s30 = AdaptiveSmoother(base_alpha=0.50, alpha_fast=0.90, speed_threshold=0.15)
        s60 = AdaptiveSmoother(base_alpha=0.50, alpha_fast=0.90, speed_threshold=0.15)
        s120 = AdaptiveSmoother(base_alpha=0.50, alpha_fast=0.90, speed_threshold=0.15)

        s30.apply(origin)
        s60.apply(origin)
        s120.apply(origin)

        y30 = s30.apply(target, dt=1.0 / 30.0)[0][0]
        for _ in range(2):
            y60 = s60.apply(target, dt=1.0 / 60.0)[0][0]
        for _ in range(4):
            y120 = s120.apply(target, dt=1.0 / 120.0)[0][0]

        self.assertAlmostEqual(y30, y60, delta=1e-4)
        self.assertAlmostEqual(y30, y120, delta=1e-4)

    def test_adaptive_smoother_pixel_dt_compensation(self):
        px_origin = [(320, 240, 0.95)] * 20
        px_target = [(324, 240, 0.95)] * 20

        s30 = AdaptiveSmoother(base_alpha=0.50, alpha_fast=0.90, speed_threshold=0.15)
        s60 = AdaptiveSmoother(base_alpha=0.50, alpha_fast=0.90, speed_threshold=0.15)
        s30.apply_pixel(px_origin, 640, 480, dt=1.0 / 30.0)
        s60.apply_pixel(px_origin, 640, 480, dt=1.0 / 60.0)

        out30 = s30.apply_pixel(px_target, 640, 480, dt=1.0 / 30.0)[0][0]
        s60.apply_pixel(px_target, 640, 480, dt=1.0 / 60.0)
        out60 = s60.apply_pixel(px_target, 640, 480, dt=1.0 / 60.0)[0][0]
        self.assertLessEqual(abs(out30 - out60), 1)

    def test_arm_raise_2p_player_switch_resets_timer_and_has_hand_pos(self):
        det = ArmRaiseGestureDetector(enabled=True, hold_seconds=2.0, cooldown_seconds=2.0, dispatch_keystroke=False)

        # Early return schema must include "hand_pos"
        empty_state = det.update_multi([], is_tracked=False, now=10.0)
        self.assertIn("hand_pos", empty_state)
        self.assertIsNone(empty_state["hand_pos"])

        p_down = [(200, 200, 0.9)] * 20
        p_down[3] = (200, 120, 0.9)
        p_down[7] = (170, 260, 0.9)
        p_down[11] = (230, 260, 0.9)

        p1_up = list(p_down)
        p1_up[11] = (230, 60, 0.95)

        p2_up = [(440, 200, 0.9)] * 20
        p2_up[3] = (440, 120, 0.9)
        p2_up[7] = (410, 260, 0.9)
        p2_up[11] = (470, 65, 0.95)

        # P1 holds arm up for 1.8s (just short of 2.0s)
        det.update_multi([p1_up, p_down], is_tracked=True, now=100.0)
        st_p1 = det.update_multi([p1_up, p_down], is_tracked=True, now=101.8)
        self.assertFalse(st_p1["triggered"])
        self.assertEqual(st_p1["player_idx"], 0)

        # On the very next frame P1 drops and P2 raises -> timer MUST reset (no instant trigger at t=102.1!)
        st_switch = det.update_multi([p_down, p2_up], is_tracked=True, now=102.1)
        self.assertFalse(st_switch["triggered"])
        self.assertEqual(st_switch["player_idx"], 1)
        self.assertEqual(st_switch["elapsed"], 0.0)

        # P2 completes a full 2.0s hold starting at 102.1 -> triggers at 104.2
        st_p2_done = det.update_multi([p_down, p2_up], is_tracked=True, now=104.2)
        self.assertTrue(st_p2_done["triggered"])
        self.assertEqual(st_p2_done["player_idx"], 1)

    def test_player_reid_extraction_and_backwards_compat(self):
        # Re-exports must point to the exact same symbols
        self.assertIs(player_slot.AppearanceSignature, player_reid.AppearanceSignature)
        self.assertIs(player_slot.LongTermIdentityProfile, player_reid.LongTermIdentityProfile)
        self.assertIs(player_slot.MultiPlayerAssociator, player_reid.MultiPlayerAssociator)
        self.assertIs(player_slot.suppress_duplicate_poses, player_reid.suppress_duplicate_poses)

        pose_a = _make_standing_pose(0.30)
        pose_b = _make_standing_pose(0.70)
        ok, score = player_reid.is_plausible_human_dancer(pose_a, w=640, h=480)
        self.assertTrue(ok)
        self.assertGreater(score, 5.0)
        self.assertEqual(player_reid.explain_plausibility_rejection(pose_a, w=640, h=480), "ok")

        # Duplicate suppression keeps distinct dancers and removes near-identical duplicate
        pose_a_dup = _make_standing_pose(0.305)
        cands = [
            (10.0, (None, pose_a, None)),
            (9.5, (None, pose_b, None)),
            (8.0, (None, pose_a_dup, None)),
        ]
        kept, suppressed = player_reid.suppress_duplicate_poses(cands, max_players=2)
        self.assertEqual(len(kept), 2)
        self.assertEqual(suppressed, 1)

    def test_body_mask_extraction_and_desk_framing(self):
        import numpy as np
        from skalitz.vision import body_mask
        from skalitz.engine import tracker as pose_tracker

        # PoseTracker staticmethod must point directly to sensor.body_mask.extract_joints_2d
        self.assertIs(pose_tracker.PoseTracker._extract_joints_2d, body_mask.extract_joints_2d)

        pose_full = _make_standing_pose(0.50)
        j2d = body_mask.extract_joints_2d(pose_full, 640, 480)
        self.assertEqual(len(j2d), 20)
        self.assertAlmostEqual(j2d[3][0], 320.0, delta=1e-3)  # Head/Nose X

        mask_full = body_mask.build_body_mask(pose_full, 320, 240)
        self.assertEqual(mask_full.shape, (240, 320))
        self.assertEqual(mask_full.dtype, np.uint8)
        self.assertGreater(int(np.count_nonzero(mask_full)), 500)

        # Desk framing: hips & legs invisible -> torso polygon must still synthesize down to bottom
        pose_desk = _make_standing_pose(0.50)
        for idx in (23, 24, 25, 26, 27, 28, 31, 32):
            pose_desk[idx] = _LM(0.50, 0.99, visibility=0.0, presence=0.0)
        mask_desk = body_mask.build_body_mask(pose_desk, 320, 240)
        self.assertEqual(mask_desk.shape, (240, 320))
        self.assertGreater(int(np.count_nonzero(mask_desk)), 300)

    def test_camera_submodules_backwards_compat_and_helpers(self):
        import numpy as np
        from sensor import camera_manager, camera_capture, framebus_reader, camera_win32

        self.assertIs(camera_manager.LatestFrameCamera, camera_capture.LatestFrameCamera)
        self.assertIs(camera_manager.FrameBusReader, framebus_reader.FrameBusReader)
        self.assertIs(camera_manager._CAMERA_HW_LOCK, camera_capture._CAMERA_HW_LOCK)
        self.assertIs(
            camera_manager.CameraManager._get_windows_camera_names_win32,
            camera_win32.get_windows_camera_names_win32,
        )

        # Fast strided black-frame check
        self.assertTrue(camera_capture.LatestFrameCamera._is_black_frame(None))
        self.assertTrue(camera_capture.LatestFrameCamera._is_black_frame(np.zeros((48, 64, 3), dtype=np.uint8)))
        self.assertFalse(camera_capture.LatestFrameCamera._is_black_frame(np.full((48, 64, 3), 120, dtype=np.uint8)))

        # Orientation helper across 0 / 90 / 180 / 270 degrees without opening hardware
        cam = camera_capture.LatestFrameCamera.__new__(camera_capture.LatestFrameCamera)
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        img[0, 0] = (10, 20, 30)
        cam.orientation = 0
        self.assertEqual(cam._apply_orientation(img).shape, (40, 60, 3))
        cam.orientation = 90
        self.assertEqual(cam._apply_orientation(img).shape, (60, 40, 3))
        cam.orientation = 180
        rot180 = cam._apply_orientation(img)
        self.assertEqual(rot180.shape, (40, 60, 3))
        self.assertEqual(tuple(rot180[-1, -1]), (10, 20, 30))
        cam.orientation = 270
        self.assertEqual(cam._apply_orientation(img).shape, (60, 40, 3))

    def test_plausibility_gate_desk_wide_arms_and_profile_spin(self):
        # Desk / upper-body pose with wide arms (score=2.06 in [1.75, 2.2), aspect=0.266 in [0.22, 0.28)) MUST pass
        lms_desk = [_LM(0.50, 0.50, visibility=0.0, presence=0.0) for _ in range(33)]
        lms_desk[0] = _LM(0.50, 0.25, visibility=0.68, presence=0.68)   # NOSE
        lms_desk[11] = _LM(0.62, 0.45, visibility=0.52, presence=0.52)  # LEFT_SHOULDER
        lms_desk[12] = _LM(0.38, 0.45, visibility=0.52, presence=0.52)  # RIGHT_SHOULDER
        lms_desk[13] = _LM(0.76, 0.49, visibility=0.18, presence=0.0)   # LEFT_ELBOW
        lms_desk[14] = _LM(0.24, 0.49, visibility=0.18, presence=0.0)   # RIGHT_ELBOW
        lms_desk[15] = _LM(0.88, 0.52, visibility=0.16, presence=0.0)   # LEFT_WRIST
        lms_desk[16] = _LM(0.12, 0.52, visibility=0.16, presence=0.0)   # RIGHT_WRIST
        ok_desk, score_desk = player_reid.is_plausible_human_dancer(lms_desk, w=640, h=480)
        self.assertTrue(ok_desk, f"Valid desk/wide-arms dancer rejected: {player_reid.explain_plausibility_rejection(lms_desk, 640, 480)}")
        self.assertGreaterEqual(score_desk, 1.75)
        self.assertLess(score_desk, 2.2)

        # Tall sideways/back-facing 360° spin (face occluded, score=2.90 in [2.6, 3.2)) MUST pass
        lms_spin = [_LM(0.50, 0.50, visibility=0.0, presence=0.0) for _ in range(33)]
        lms_spin[0] = _LM(0.50, 0.18, visibility=0.10, presence=0.10)   # NOSE (occluded during spin)
        lms_spin[11] = _LM(0.535, 0.28, visibility=0.45, presence=0.45) # LEFT_SHOULDER
        lms_spin[12] = _LM(0.465, 0.28, visibility=0.40, presence=0.40) # RIGHT_SHOULDER
        lms_spin[13] = _LM(0.55, 0.44, visibility=0.35, presence=0.35)  # LEFT_ELBOW
        lms_spin[14] = _LM(0.45, 0.44, visibility=0.30, presence=0.30)  # RIGHT_ELBOW
        lms_spin[23] = _LM(0.53, 0.56, visibility=0.45, presence=0.45)  # LEFT_HIP
        lms_spin[24] = _LM(0.47, 0.56, visibility=0.40, presence=0.40)  # RIGHT_HIP
        lms_spin[25] = _LM(0.53, 0.76, visibility=0.25, presence=0.25)  # LEFT_KNEE
        lms_spin[26] = _LM(0.47, 0.76, visibility=0.20, presence=0.20)  # RIGHT_KNEE
        ok_spin, score_spin = player_reid.is_plausible_human_dancer(lms_spin, w=640, h=480)
        self.assertTrue(ok_spin, f"Valid tall profile spin rejected: {player_reid.explain_plausibility_rejection(lms_spin, 640, 480)}")
        self.assertGreaterEqual(score_spin, 2.6)
        self.assertLess(score_spin, 3.2)

        # Flat horizontal furniture artifact without strong face+shoulders MUST remain rejected
        lms_flat = [_LM(0.50, 0.50, visibility=0.0, presence=0.0) for _ in range(33)]
        lms_flat[0] = _LM(0.50, 0.45, visibility=0.20, presence=0.20)
        lms_flat[11] = _LM(0.75, 0.50, visibility=0.35, presence=0.35)
        lms_flat[12] = _LM(0.25, 0.50, visibility=0.35, presence=0.35)
        lms_flat[13] = _LM(0.85, 0.51, visibility=0.30, presence=0.30)
        lms_flat[14] = _LM(0.15, 0.51, visibility=0.30, presence=0.30)
        lms_flat[23] = _LM(0.70, 0.58, visibility=0.30, presence=0.30)
        lms_flat[24] = _LM(0.30, 0.58, visibility=0.30, presence=0.30)
        ok_flat, _ = player_reid.is_plausible_human_dancer(lms_flat, w=640, h=480)
        self.assertFalse(ok_flat)

    def test_pose_tracker_adaptive_infer_width_hysteresis(self):
        from skalitz.engine.tracker import PoseTracker

        pt = PoseTracker.__new__(PoseTracker)
        pt.max_players = 1
        pt._adaptive_infer_enabled = True
        pt._adaptive_tier_idx = 0
        pt._infer_ms_ema = None
        pt._slow_streak = 0
        pt._fast_streak = 0

        # Load that scales with the inference width (the cost is quoted at 640px)
        # Fast PC (15ms = 66 FPS) stays locked at 640px
        for _ in range(30):
            w = pt._update_adaptive_infer_width(15.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(w, 640)

        # Sub-30 FPS CPU (38ms = 26 FPS, like Full AI under game load) steps down gently 640 -> 480
        for _ in range(25):
            w = pt._update_adaptive_infer_width(38.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(w, 480)

        # Overloaded CPU (110ms = ~9 FPS) steps down 480 -> 384 -> 320
        for _ in range(45):
            w = pt._update_adaptive_infer_width(110.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(w, 320)

        # Recovered CPU (14ms) steps back up 320 -> 384 -> 480 -> 640 cleanly with hysteresis
        for _ in range(160):
            w = pt._update_adaptive_infer_width(14.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(w, 640)

    def test_pose_tracker_quality_settings_modes(self):
        from skalitz.engine.tracker import PoseTracker

        pt = PoseTracker.__new__(PoseTracker)
        pt.segmentation_mode = "accurate"

        # Performance: Low (320p fixed) + Fast (geometric, requires detector reinit)
        reinit = pt._apply_quality_settings({"infer_quality_mode": "low", "segmentation_mode": "fast"})
        self.assertTrue(reinit)
        self.assertEqual(pt.segmentation_mode, "fast")
        self.assertEqual(pt.infer_quality_mode, "low")
        self.assertFalse(pt._adaptive_infer_enabled)
        self.assertEqual(pt._fixed_infer_max_w, 320)

        # Balanced: Auto adaptive + Accurate (AI neural mask)
        reinit2 = pt._apply_quality_settings({"infer_quality_mode": "auto", "segmentation_mode": "accurate"})
        self.assertTrue(reinit2)
        self.assertEqual(pt.segmentation_mode, "accurate")
        self.assertTrue(pt._adaptive_infer_enabled)
        self.assertEqual(pt._fixed_infer_max_w, 640)

        # High: 640p fixed + Accurate (no detector reinit needed when seg unchanged)
        reinit3 = pt._apply_quality_settings({"infer_quality_mode": "high", "segmentation_mode": "accurate"})
        self.assertFalse(reinit3)
        self.assertFalse(pt._adaptive_infer_enabled)
        self.assertEqual(pt._fixed_infer_max_w, 640)

    def test_fast_pixelated_neural_silhouette_and_mode_switch(self):
        import numpy as np
        from skalitz.engine.player_slot import PlayerSlotState

        slot = PlayerSlotState(slot_index=0, cfg={})

        # Synthetic 160x120 neural segmentation tensor with a solid torso blob in the center
        prob = np.zeros((120, 160, 1), dtype=np.float32)
        prob[24:96, 52:108, 0] = 0.92

        class _FakeSegMask:
            def __init__(self, arr):
                self._arr = arr

            def numpy_view(self):
                return self._arr

        fallback_called = []

        def _sentinel_fallback(norm_lm, mw, mh):
            fallback_called.append(True)
            return np.full((mh, mw), 128, dtype=np.uint8)

        # 1. Fast mode uses real neural mask -> 80x60 -> 320x240 INTER_NEAREST (4x4 pixel blocks)
        mask_fast = slot._build_player_mask(
            seg_mask_obj=_FakeSegMask(prob),
            norm_lm=None,
            mw=320,
            mh=240,
            build_body_mask_fn=_sentinel_fallback,
            segmentation_mode="fast",
        )
        self.assertEqual(mask_fast.shape, (240, 320))
        self.assertEqual(fallback_called, [])
        self.assertEqual(slot._seg_prob_ema.shape, (60, 80))
        self.assertGreater(int(np.count_nonzero(mask_fast)), 1000)
        # Every 4x4 block in 320x240 must be uniform (pure INTER_NEAREST upscaling from 80x60)
        blocks = mask_fast.reshape(60, 4, 80, 4)
        self.assertTrue(np.all(blocks == blocks[:, :1, :, :1]))

        # 2. Switching seamlessly from fast (60x80 EMA) -> accurate (240x320 EMA) must not fail
        mask_acc = slot._build_player_mask(
            seg_mask_obj=_FakeSegMask(prob),
            norm_lm=None,
            mw=320,
            mh=240,
            build_body_mask_fn=_sentinel_fallback,
            segmentation_mode="accurate",
        )
        self.assertEqual(mask_acc.shape, (240, 320))
        self.assertEqual(slot._seg_prob_ema.shape, (240, 320))
        self.assertGreater(int(np.count_nonzero(mask_acc)), 1000)

        # 3. Fallback to geometric mask only when seg_mask_obj is None
        mask_fb = slot._build_player_mask(
            seg_mask_obj=None,
            norm_lm=None,
            mw=320,
            mh=240,
            build_body_mask_fn=_sentinel_fallback,
            segmentation_mode="fast",
        )
        self.assertEqual(len(fallback_called), 1)
        self.assertEqual(int(mask_fb[0, 0]), 128)

    def test_calibrator_stereo_z_persistence_and_scale_clamp(self):
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        calib = SkeletonCalibrator(target_height_m=1.75, cfg={"baseline_z_m": 2.2, "hip_height_m": 1.0})
        # Narrow sideways Tier 3 pose (raw_height = 0.42m) MUST clamp scale <= 1.42 (no 3.7m giant hands)
        joints = [(0.0, 0.0, 0.0, 0.9) for _ in range(20)]
        joints[3] = (0.0, -0.10, 0.0, 0.9)   # Head close to shoulders (sideways/lean)
        joints[4] = (0.04, -0.05, 0.0, 0.9)  # ShL narrow
        joints[8] = (-0.04, -0.05, 0.0, 0.9) # ShR narrow
        joints[14] = (0.0, 0.0, 0.0, 0.0)    # Ankles hidden
        joints[18] = (0.0, 0.0, 0.0, 0.0)
        joints[0] = (0.0, 0.0, 0.0, 0.0)     # Hip hidden -> Tier 3
        self.assertTrue(calib.calibrate(joints, legs_visible=False, hips_visible=False))
        self.assertLessEqual(calib.scale, 1.30)
        self.assertGreaterEqual(calib.scale, 0.85)

        # Close-room stereo Z (1.20m) MUST clamp into Kinect v1's lobby play-zone (>= 1.75m)
        joints[0] = (0.0, 0.0, 0.0, 0.9)
        t_close = calib.transform(joints, stereo_depths={0: (0.0, 0.0, 1.20, 0.9), 2: (0.0, 0.4, 1.20, 0.9)})
        self.assertGreaterEqual(t_close[0][2], 1.74)

        # Stereo baseline Z (2.50m) MUST persist on frames where stereo_depths is None / empty
        calib.reset()
        calib.calibrate(joints)
        t1 = calib.transform(joints, stereo_depths={0: (0.0, 0.0, 2.50, 0.9), 2: (0.0, 0.4, 2.50, 0.9)})
        self.assertAlmostEqual(t1[0][2], 2.50, delta=0.05)
        t2 = calib.transform(joints, stereo_depths=None)
        self.assertAlmostEqual(t2[0][2], 2.50, delta=0.05)
        t3 = calib.transform(joints, stereo_depths={})
        self.assertAlmostEqual(t3[0][2], 2.50, delta=0.05)

    def test_adaptive_smoother_damps_single_frame_hand_teleport(self):
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
        base = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        base[11] = (0.25, 1.20, 2.0, 0.95)  # HandRight
        s.apply(base, dt=1.0 / 30.0)

        # 1-frame MediaPipe L/R swap glitch: HandRight jumps -1.10m while HipCenter stays put
        glitch = list(base)
        glitch[11] = (-0.85, 1.20, 2.0, 0.95)
        out_glitch = s.apply(glitch, dt=1.0 / 30.0)
        # Displacement must be heavily damped (<0.30m instead of 1.05m teleport!)
        self.assertLess(abs(out_glitch[11][0] - 0.25), 0.30)

        # Also catch moderate 0.40m single-frame limb glitches (previously bypassed 0.55m threshold)
        s.reset()
        s.apply(base, dt=1.0 / 30.0)
        glitch_med = list(base)
        glitch_med[11] = (0.65, 1.20, 2.0, 0.95)
        out_med = s.apply(glitch_med, dt=1.0 / 30.0)
        self.assertLess(abs(out_med[11][0] - 0.25), 0.14)

    def test_adaptive_smoother_decoupled_xy_z_and_calm_stationary_extremities(self):
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
        base = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        base[11] = (0.25, 1.20, 2.0, 0.95)
        s.apply(base, dt=1.0 / 30.0)

        # Stationary micro-jitter on HandRight (+8mm XY, +8mm Z) must stay calm (<=0.56 alpha, not 0.94!)
        jitter = list(base)
        jitter[11] = (0.258, 1.200, 2.008, 0.95)
        out_j = s.apply(jitter, dt=1.0 / 30.0)
        self.assertLessEqual(out_j[11][0] - 0.25, 0.008 * 0.60)
        self.assertLessEqual(out_j[11][2] - 2.0, 0.008 * 0.55)

        # Pure Z noise spike (+0.12m Z, +0.005m XY) must NOT inflate XY smoothing alpha
        s.reset()
        s.apply(base, dt=1.0 / 30.0)
        z_spike = list(base)
        z_spike[11] = (0.255, 1.200, 2.120, 0.95)
        out_zs = s.apply(z_spike, dt=1.0 / 30.0)
        self.assertLessEqual(out_zs[11][0] - 0.25, 0.005 * 0.60)

        # Fast real XY swing (+0.20m) still responds instantaneously (> 0.88)
        s.reset()
        s.apply(base, dt=1.0 / 30.0)
        fast_xy = list(base)
        fast_xy[11] = (0.45, 1.20, 2.0, 0.95)
        out_fast = s.apply(fast_xy, dt=1.0 / 30.0)
        self.assertGreater(out_fast[11][0] - 0.25, 0.20 * 0.88)

    def test_skeleton_calibrator_zero_limb_stereo_popping_and_scale_refinement(self):
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        calib = SkeletonCalibrator(target_height_m=1.75, cfg={"baseline_z_m": 2.2, "hip_height_m": 1.0})
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[0] = (0.0, 0.0, 0.0, 0.95)     # HipCenter
        joints[2] = (0.0, -0.48, 0.0, 0.95)   # ShoulderCenter
        joints[3] = (0.0, -0.75, 0.0, 0.95)   # Head
        joints[4] = (0.20, -0.48, 0.0, 0.95)  # ShoulderLeft
        joints[8] = (-0.20, -0.48, 0.0, 0.95) # ShoulderRight
        joints[10] = (-0.25, -0.25, -0.15, 0.95) # WristRight
        joints[11] = (-0.27, -0.18, -0.20, 0.95) # HandRight
        joints[14] = (0.10, 0.85, 0.0, 0.95)  # AnkleLeft
        joints[18] = (-0.10, 0.85, 0.0, 0.95) # AnkleRight
        calib.calibrate(joints)

        # Simulate stereo match popping on/off on WristRight(10) and HandRight(11) while torso Z is steady at 2.10m
        wrist_zs, hand_zs = [], []
        for tick in range(10):
            stereo = {0: (0.0, 0.0, 2.10, 0.92), 2: (0.0, 0.48, 2.10, 0.92)}
            if tick % 2 == 0:
                stereo[10] = (-0.25, 0.25, 1.45, 0.85)
                stereo[11] = (-0.27, 0.18, 2.95, 0.85)
            out = calib.transform(joints, stereo_depths=stereo)
            wrist_zs.append(out[10][2])
            hand_zs.append(out[11][2])
        self.assertLess(max(wrist_zs) - min(wrist_zs), 0.005, "Limb stereo mismatches must not pop Wrist Z")
        self.assertLess(max(hand_zs) - min(hand_zs), 0.005, "Limb stereo mismatches must not pop Hand Z")

        # Progressive upright scale refinement converges smoothly from skewed initial scale
        calib.scale = 1.35
        calib._scale_samples = 0
        for _ in range(25):
            calib.refine_full_body_scale(joints)
        expected_scale = 1.75 / 1.60  # head -0.75 to ankle +0.85 => 1.60m
        self.assertLess(abs(calib.scale - expected_scale), 0.04)

    def test_hand_anchor_anatomical_stretch_and_backward_fold_guard(self):
        import math
        from skalitz.kinematics.pose_filters import HandAnchorFilter

        haf = HandAnchorFilter(hand_length=0.12)
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[9] = (0.20, 0.20, 0.0, 0.95)   # ElbowRight
        joints[10] = (0.20, 0.00, 0.0, 0.95)  # WristRight (forearm vector = (0, -1, 0))

        # 1) Over-stretched hand (0.35m past wrist) must be clamped <= 0.165m
        joints[11] = (0.20, -0.35, 0.0, 0.92)
        out_stretch = haf.apply(joints)
        d_stretch = math.dist(out_stretch[11][:3], out_stretch[10][:3])
        self.assertLessEqual(d_stretch, 0.165)

        # 2) Impossibly backward-folded hand (pointing straight back toward elbow along +Y) must pull forward
        joints[11] = (0.20, 0.12, 0.0, 0.92)
        out_fold = haf.apply(joints)
        self.assertLess(out_fold[11][1], out_fold[10][1], "Backward-folded hand must pull toward forearm direction")

    def test_slot_snap_c0_continuous_across_deadzone(self):
        from skalitz.kinematics.pose_filters import apply_slot_snap

        cfg = {"slot_snap_enabled": True, "slot_snap_gain": 1.30, "slot_snap_deadzone": 0.06}
        below = [(0.0599, 1.0, 2.0, 0.95)] * 20
        above = [(0.0601, 1.0, 2.0, 0.95)] * 20
        out_below = apply_slot_snap(below, cfg=cfg)
        out_above = apply_slot_snap(above, cfg=cfg)
        self.assertLess(abs(out_above[0][0] - out_below[0][0]), 0.001, "Slot snap must be continuous across deadzone")

    def test_camera_space_y_tracker_squat_jump_and_desk_stability(self):
        from skalitz.kinematics.pose_filters import CameraSpaceYTracker, apply_camera_space_y_translation

        tracker_y = CameraSpaceYTracker(cfg={"camera_y_bounce_tracking": True})
        standing = _make_standing_pose(0.50)
        # Initialize standing baseline (sh_y=0.34, hip_y=0.58 => torso=0.24)
        dy_init = tracker_y.update(standing, dt=1.0 / 30.0)
        self.assertAlmostEqual(dy_init, 0.0, delta=1e-4)

        # Squat down: hips drop from 0.58 to 0.72 (+0.14 norm => ~-0.29m)
        squat = _make_standing_pose(0.50)
        squat[11] = _LM(0.58, 0.48)
        squat[12] = _LM(0.42, 0.48)
        squat[23] = _LM(0.56, 0.72)
        squat[24] = _LM(0.44, 0.72)
        for _ in range(5):
            dy_squat = tracker_y.update(squat, dt=1.0 / 30.0)
        self.assertLess(dy_squat, -0.18, f"Squat must drop skeleton Y cleanly, got {dy_squat}")

        # Jump up: hips rise from 0.58 to 0.46 (-0.12 norm => ~+0.25m)
        jump = _make_standing_pose(0.50)
        jump[11] = _LM(0.58, 0.22)
        jump[12] = _LM(0.42, 0.22)
        jump[23] = _LM(0.56, 0.46)
        jump[24] = _LM(0.44, 0.46)
        for _ in range(8):
            dy_jump = tracker_y.update(jump, dt=1.0 / 30.0)
        self.assertGreater(dy_jump, 0.12, f"Jump must lift skeleton Y cleanly, got {dy_jump}")

        # Desk mode (hips invisible): offset decays back toward 0 and relative geometry stays intact
        base_j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        base_j[3] = (0.0, 1.75, 2.0, 0.95)
        shifted = apply_camera_space_y_translation(base_j, jump, tracker_y, dt=1.0 / 30.0)
        self.assertAlmostEqual(shifted[3][1] - shifted[0][1], 0.75, delta=1e-4)

    def test_player_slot_palm_center_and_per_leg_independent_synthesis(self):
        import numpy as np
        from skalitz.vision.body_mask import extract_joints_2d, build_body_mask
        from skalitz.engine.player_slot import PlayerSlotState

        slot = PlayerSlotState(slot_index=0, cfg={"person_lock_enabled": False})
        norm = _make_standing_pose(0.50)
        # Set INDEX & PINKY symmetrically around palm center on Right hand
        norm[18] = _LM(0.32, 0.64)  # RIGHT_PINKY
        norm[20] = _LM(0.36, 0.66)  # RIGHT_INDEX
        # Occlude ONLY Right ankle (28) while Left leg (25, 27, 31) remains fully visible
        norm[28] = _LM(0.44, 0.95, visibility=0.05, presence=0.05)

        world = [_LM(0.0, 0.0, 0.0) for _ in range(33)]
        world[0] = _LM(0.0, -0.75, 0.0)
        world[7] = _LM(0.08, -0.75, 0.0)
        world[8] = _LM(-0.08, -0.75, 0.0)
        world[11] = _LM(0.20, -0.45, 0.0)
        world[12] = _LM(-0.20, -0.45, 0.0)
        world[13] = _LM(0.24, -0.20, 0.0)
        world[14] = _LM(-0.24, -0.20, 0.0)
        world[15] = _LM(0.26, 0.00, 0.0)
        world[16] = _LM(-0.26, 0.00, 0.0)
        world[18] = _LM(-0.30, 0.08, 0.0)  # RIGHT_PINKY
        world[20] = _LM(-0.22, 0.12, 0.0)  # RIGHT_INDEX (midpoint = (-0.26, 0.10))
        world[23] = _LM(0.10, 0.0, 0.0)
        world[24] = _LM(-0.10, 0.0, 0.0)
        world[25] = _LM(0.18, 0.42, -0.10)  # Left knee raised/forward
        world[26] = _LM(-0.10, 0.45, 0.0)   # Right knee visible
        world[27] = _LM(0.22, 0.80, -0.05)  # Left ankle clearly visible
        world[31] = _LM(0.24, 0.85, -0.15)  # Left foot

        dummy_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        pf = slot.process_detection(
            world_lm=world,
            norm_lm=norm,
            seg_mask_obj=None,
            frame_bgr=dummy_bgr,
            frame_left=None,
            stereo_engine=None,
            stereo_mode="disabled",
            extract_joints_2d_fn=extract_joints_2d,
            build_body_mask_fn=build_body_mask,
            dt_infer=1.0 / 30.0,
            w=640,
            h=480,
        )
        self.assertIsNotNone(pf)
        self.assertTrue(pf.tracked)
        # Left ankle (joint 14) must remain TRACKED (high conf >= 0.9), NOT wiped to synthesized 0.35!
        self.assertGreater(pf.kinect_joints[14][3], 0.80)
        # Right knee (joint 17) was visible so it must remain TRACKED, while only occluded right ankle (18) is inferred
        self.assertGreater(pf.kinect_joints[17][3], 0.80)
        self.assertAlmostEqual(pf.kinect_joints[18][3], 0.35, delta=0.05)

    def test_phone_camera_webapp_prevents_standby_fps_lock_and_hidden_video_throttle(self):
        html_path = ROOT_DIR / "assets" / "webapp" / "mobile_webapp.html"
        html = html_path.read_text(encoding="utf-8")
        # Auto-dim eco video surface must stay >= 64x48 (never 2x2) so mobile browsers don't throttle rVFC to 12-15 FPS
        self.assertIn("width: 64px !important;", html)
        self.assertNotIn("width: 2px !important;", html)
        # Standby wake must verify actual track frameRate and reopen camera if stuck below target FPS
        self.assertIn("actualFps", html)
        self.assertIn("applyStandbyFpsThrottle(false).then", html)

    def test_ds4_imu_offset_stays_locked_during_0g_freefall_on_report_0x11(self):
        import struct
        from sensor.ds4_controller import DS4Controller

        # Build a realistic Sony DS4 Bluetooth Report 0x11 (78 bytes):
        # bytes 13..14 = 16-bit hardware timestamp (~7200), bytes 15..20 = gyro, bytes 21..26 = accel
        rep_rest = bytearray(78)
        rep_rest[0] = 0x11
        struct.pack_into("<H", rep_rest, 13, 7200)            # timestamp
        struct.pack_into("<hhh", rep_rest, 15, 5, -3, 2)      # gyro
        struct.pack_into("<hhh", rep_rest, 21, -80, 7800, 1700)  # accel (~1G)

        # Frame 1: locks offset=15, block_a=False
        _, _, _, ax1, ay1, az1, _, off, blk_a, locked, zc, _ = DS4Controller.resolve_imu_sample(
            bytes(rep_rest), default_offset=15, detected_imu_offset=None,
            detected_accel_is_block_a=False, imu_offset_locked=False,
            consecutive_zero_accel=0, is_official_sony=True,
        )
        self.assertEqual(off, 15)
        self.assertFalse(blk_a)
        self.assertTrue(locked)
        self.assertEqual((ax1, ay1, az1), (-80, 7800, 1700))

        # Frame 2..12: sustained 0G free-fall during a fast downward dance swing while timestamp ticks
        for tick in range(10):
            rep_ff = bytearray(78)
            rep_ff[0] = 0x11
            struct.pack_into("<H", rep_ff, 13, 7200 + tick * 20)
            struct.pack_into("<hhh", rep_ff, 15, 12, -8, 4)
            struct.pack_into("<hhh", rep_ff, 21, 10, -20, 15)  # raw_mag ~ 27 < 200
            _, _, _, ax_f, ay_f, az_f, _, off, blk_a, locked, zc, _ = DS4Controller.resolve_imu_sample(
                bytes(rep_ff), default_offset=15, detected_imu_offset=off,
                detected_accel_is_block_a=blk_a, imu_offset_locked=locked,
                consecutive_zero_accel=zc, is_official_sony=True,
            )
            self.assertEqual(off, 15, "0G free-fall must NEVER shift Report 0x11 offset from 15 to 13")
            self.assertFalse(blk_a, "0G free-fall must NEVER flip Sony DS4 accel to Block A")
            self.assertTrue(locked)
            self.assertEqual((ax_f, ay_f, az_f), (10, -20, 15))

    def test_adaptive_smoother_slow_precise_ramp_and_22fps_jitter_suppression(self):
        from skalitz.kinematics.pose_filters import CameraSpaceXTracker

        # 1) Stationary held pose with +-2.5 cm alternating jitter at 22 FPS (dt=45ms, reproducing t=324s telemetry):
        #    One-Euro filtered derivative must cancel alternating noise and cut jitter amplitude by > 60%.
        s_jit = AdaptiveSmoother(base_alpha=0.65, alpha_fast=0.92, speed_threshold=0.15)
        dt_22 = 0.045
        ys_out = []
        for k in range(30):
            raw_y = 1.64 + (0.025 if (k % 2 == 0) else -0.025)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[11] = (0.0, raw_y, 1.50, 0.95)
            out = s_jit.apply(pose, dt=dt_22)
            ys_out.append(out[11][1])
        steady_amp = 0.5 * (max(ys_out[10:]) - min(ys_out[10:]))
        self.assertLess(
            steady_amp, 0.010,
            f"Held pose +-2.5cm jitter at 22 FPS must damp below +-1.0cm (got +-{steady_amp*100:.2f}cm)",
        )

        # 2) Slow precise continuous ramp (0.30 m/s in +X at 30 FPS, reproducing t=21s telemetry):
        #    Must track monotonically (zero sign flips), smooth velocity, and small steady-state phase lag (< 2.5cm).
        s_ramp = AdaptiveSmoother(base_alpha=0.65, alpha_fast=0.92, speed_threshold=0.15)
        dt_30 = 1.0 / 30.0
        xs_out = []
        xs_raw = []
        for k in range(30):
            rx = 0.30 * (k * dt_30)
            xs_raw.append(rx)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[11] = (rx, 1.20, 1.70, 0.95)
            out = s_ramp.apply(pose, dt=dt_30)
            xs_out.append(out[11][0])
        vels = [(xs_out[i] - xs_out[i - 1]) / dt_30 for i in range(1, len(xs_out))]
        self.assertTrue(all(v > 0.0 for v in vels), f"Slow continuous ramp must never reverse velocity: {vels}")
        steady_vels = vels[10:]
        self.assertGreater(min(steady_vels), 0.26, f"Slow ramp velocity dropped too low: {steady_vels}")
        self.assertLess(max(steady_vels), 0.34, f"Slow ramp velocity spiked too high: {steady_vels}")
        steady_lag_m = xs_raw[-1] - xs_out[-1]
        self.assertLess(steady_lag_m, 0.025, f"Slow 0.30 m/s ramp lag too high: {steady_lag_m*100:.2f}cm")

        # 3) CameraSpaceXTracker 1D One-Euro calms small hip sway while staying agile on deliberate lateral steps
        tx = CameraSpaceXTracker(cfg={"camera_x_slot_tracking": True})
        p_center = _make_standing_pose(0.50)
        tx.update(p_center, dt=dt_30)
        sway_vals = []
        for k in range(20):
            # +-3.5% hip sway around center (outside 2.5% deadzone)
            p_sway = _make_standing_pose(0.50 + (0.035 if k % 2 == 0 else -0.035))
            sway_vals.append(tx.update(p_sway, dt=dt_30))
        self.assertLess(max(sway_vals[6:]) - min(sway_vals[6:]), 0.025)

        # Deliberate step to Slot Right (cam_x = 0.28 -> positive X, true 1:1 metric target ~0.43m)
        p_step = _make_standing_pose(0.28)
        for _ in range(15):
            off_step = tx.update(p_step, dt=dt_30)
        self.assertGreater(off_step, 0.35)
        self.assertLess(off_step, 0.45, "1:1 metric lateral scale must not overshoot real room width")

    def test_adaptive_smoother_prevents_hand_wrist_slingshot_on_fast_swing(self):
        import math

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
        pose0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        pose0[9] = (0.20, 1.25, 2.00, 0.95)   # ElbowRight
        pose0[10] = (0.20, 1.00, 2.00, 0.95)  # WristRight (25cm forearm)
        pose0[11] = (0.20, 0.90, 2.00, 0.95)  # HandRight (10cm past wrist)
        s.apply(pose0, dt=1.0 / 30.0)

        # Fast legitimate arm swing: wrist moves 30cm (< 35cm guard) while hand tip moves 38cm (> 35cm guard).
        # Hand must NOT stall behind wrist (no 49cm stretch or 167deg backward fold!).
        pose1 = list(pose0)
        pose1[9] = (0.35, 1.35, 1.95, 0.95)
        pose1[10] = (0.50, 1.00, 1.95, 0.95)
        pose1[11] = (0.58, 0.90, 1.95, 0.95)
        out = s.apply(pose1, dt=1.0 / 30.0)
        hw_len = math.dist(out[11][:3], out[10][:3])
        self.assertLessEqual(hw_len, 0.17, f"Hand stretched away from wrist during fast swing: {hw_len*100:.1f}cm")
        ew = (out[10][0] - out[9][0], out[10][1] - out[9][1], out[10][2] - out[9][2])
        hw = (out[11][0] - out[10][0], out[11][1] - out[10][1], out[11][2] - out[10][2])
        dot = (ew[0] * hw[0] + ew[1] * hw[1] + ew[2] * hw[2]) / (math.dist(out[10][:3], out[9][:3]) * hw_len)
        self.assertGreater(dot, -0.20, f"Hand folded backward against forearm (cos={dot:.2f})")

    def test_ds4_imu_antialias_filter_preserves_dance_band_and_rejects_hf_noise(self):
        import math
        from sensor.ds4_controller import DS4ImuAntiAliasFilter

        lpf = DS4ImuAntiAliasFilter(cutoff_hz=35.0)
        # 500 Hz stream (dt = 2 ms)
        dt = 0.002
        # 1) 5 Hz dance wave must pass with >95% amplitude after settling
        peaks_5hz = []
        for i in range(400):
            t = i * dt
            val = math.sin(2.0 * math.pi * 5.0 * t)
            acc, gyro = lpf.update((val, 1.0, 0.0), (val, 0.0, 0.0), t)
            if i >= 150:
                peaks_5hz.append(abs(acc[0]))
        self.assertGreater(max(peaks_5hz), 0.95, f"5 Hz dance signal attenuated too much: {max(peaks_5hz):.3f}")

        # 2) 150 Hz mechanical vibration above 50 Hz Nyquist must be strongly attenuated (<0.30)
        lpf.reset()
        peaks_150hz = []
        for i in range(400):
            t = i * dt
            val = math.sin(2.0 * math.pi * 150.0 * t)
            acc, _ = lpf.update((val, 1.0, 0.0), (0.0, 0.0, 0.0), t)
            if i >= 100:
                peaks_150hz.append(abs(acc[0]))
        self.assertLess(max(peaks_150hz), 0.30, f"150 Hz aliasing noise not attenuated enough: {max(peaks_150hz):.3f}")

    def test_adaptive_smoother_2nd_order_holt_slow_move_direction_stability(self):
        import math
        import random
        import statistics

        random.seed(42)
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
        dt = 1.0 / 30.0
        # Noisy slow precise ramp (0.35 m/s X + 0.15 m/s Y, realistic MediaPipe Lite jitter: 8mm XY / 16mm Z)
        outs = []
        trues = []
        for k in range(100):
            tx, ty, tz = 0.35 * k * dt, 1.20 + 0.15 * k * dt, 1.80
            trues.append((tx, ty, tz))
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[9] = (tx - 0.25, ty + 0.15, tz, 0.95)
            pose[10] = (tx - 0.10, ty, tz, 0.95)
            pose[11] = (tx + random.gauss(0, 0.008), ty + random.gauss(0, 0.008), tz + random.gauss(0, 0.016), 0.95)
            out = s.apply(pose, dt=dt)
            outs.append(out[11][:3])

        ux, uy = 0.35 / math.hypot(0.35, 0.15), 0.15 / math.hypot(0.35, 0.15)
        lags_ms = []
        angs_xy = []
        prev_v = None
        for k in range(25, 98):
            err = (trues[k][0] - outs[k][0]) * ux + (trues[k][1] - outs[k][1]) * uy
            lags_ms.append(err / math.hypot(0.35, 0.15) * 1000.0)
            vx = (outs[k][0] - outs[k - 1][0]) / dt
            vy = (outs[k][1] - outs[k - 1][1]) / dt
            vxy = math.hypot(vx, vy)
            if prev_v is not None and vxy > 0.05 and prev_v[2] > 0.05:
                d = max(-1.0, min(1.0, (vx * prev_v[0] + vy * prev_v[1]) / (vxy * prev_v[2])))
                angs_xy.append(math.degrees(math.acos(d)))
            prev_v = (vx, vy, vxy)

        self.assertLess(statistics.mean(lags_ms), 18.0, f"Slow-ramp phase lag too high: {statistics.mean(lags_ms):.1f}ms")
        self.assertLess(statistics.median(angs_xy), 24.0, f"Slow-ramp XY direction jitter too high: {statistics.median(angs_xy):.1f}deg")

    def test_frontal_z_energy_factor_preservation_and_calm_torso_depth(self):
        import math
        import statistics
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        # 1) SkeletonCalibrator damps torso Z breathing (0.72x) while preserving full limb depth_gain (0.78)
        calib = SkeletonCalibrator(target_height_m=1.75, cfg={"baseline_z_m": 2.2, "hip_height_m": 1.0, "depth_gain": 0.78})
        calib.is_calibrated = True
        calib.scale = 1.0
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[8] = (-0.20, -0.45, -0.20, 0.95)   # ShoulderRight (torso)
        joints[11] = (-0.25, -0.20, -0.40, 0.95)  # HandRight (limb)
        out_c = calib.transform(joints)
        sh_dz = abs(out_c[8][2] - 2.2)
        hd_dz = abs(out_c[11][2] - 2.2)
        self.assertAlmostEqual(sh_dz, 0.20 * 0.78 * 0.72, delta=0.005)
        self.assertAlmostEqual(hd_dz, 0.40 * 0.78, delta=0.005)

        # 2) Frontal Z thrust (1.5 Hz, 0.35m Z amplitude) must retain >= 80% linear kinetic energy
        #    so Legacy Lab's CurrentEnergyFactor does not falsely trigger PERFECT_MALUS.
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
        dt = 1.0 / 30.0
        gt_z, out_z = [], []
        for k in range(80):
            t = k * dt
            z_true = 1.8 + 0.35 * math.sin(2.0 * math.pi * 1.5 * t)
            gt_z.append(z_true)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[11] = (0.20, 1.25, 1.8 + (z_true - 1.8) * 0.78, 0.95)
            out_z.append(s.apply(pose, dt=dt)[11][2])
        gt_vz = [abs(gt_z[i] - gt_z[i - 1]) / dt for i in range(20, 80)]
        ou_vz = [abs(out_z[i] - out_z[i - 1]) / dt for i in range(20, 80)]
        e_ratio = statistics.mean(ou_vz) / statistics.mean(gt_vz)
        # Input is scaled by depth_gain=0.78 (ceiling=0.780); >= 0.75 proves >96% filter pass-through
        self.assertGreaterEqual(e_ratio, 0.75, f"Frontal Z energy ratio too low for EnergyFactor: {e_ratio:.3f}")

    def test_session_body_cache_passive_learning_rigid_limb_and_ephemeral_reset(self):
        import math
        import time
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.engine.player_slot import PlayerSlotState

        cache = SessionBodyCache()
        # Clean standing pose in Kinect meters:
        # UpperArm = 0.30m, Forearm = 0.26m, Thigh = 0.42m, Calf = 0.40m
        def make_clean_pose():
            j = [(0.0, 1.0, 2.10, 0.95) for _ in range(20)]
            j[2] = (0.0, 1.50, 2.10, 0.95)     # ShoulderCenter (torso=0.50m)
            j[4] = (-0.20, 1.48, 2.10, 0.95)   # ShoulderLeft
            j[5] = (-0.20, 1.18, 2.10, 0.95)   # ElbowLeft (0.30m)
            j[6] = (-0.20, 0.92, 2.10, 0.95)   # WristLeft (0.26m)
            j[7] = (-0.20, 0.82, 2.10, 0.95)   # HandLeft
            j[8] = (0.20, 1.48, 2.10, 0.95)    # ShoulderRight
            j[9] = (0.20, 1.18, 2.10, 0.95)    # ElbowRight (0.30m)
            j[10] = (0.20, 0.92, 2.10, 0.95)   # WristRight (0.26m)
            j[11] = (0.20, 0.82, 2.10, 0.95)   # HandRight
            j[12] = (-0.10, 0.98, 2.10, 0.95)  # HipLeft
            j[13] = (-0.10, 0.56, 2.10, 0.95)  # KneeLeft (0.42m)
            j[14] = (-0.10, 0.16, 2.10, 0.95)  # AnkleLeft (0.40m)
            j[15] = (-0.10, 0.10, 2.00, 0.95)  # FootLeft
            j[16] = (0.10, 0.98, 2.10, 0.95)   # HipRight
            j[17] = (0.10, 0.56, 2.10, 0.95)   # KneeRight (0.42m)
            j[18] = (0.10, 0.16, 2.10, 0.95)   # AnkleRight (0.40m)
            j[19] = (0.10, 0.10, 2.00, 0.95)   # FootRight
            return j

        norm_in = _make_standing_pose(0.50)
        # 1) Low-confidence & edge-clipped outliers must be ignored
        bad_pose = make_clean_pose()
        bad_pose[6] = (-0.20, 0.50, 2.10, 0.40)   # low conf stretched left forearm
        bad_pose[10] = (0.20, 0.50, 2.10, 0.40)   # low conf stretched right forearm
        for _ in range(15):
            cache.observe(bad_pose, norm_in)
        self.assertIsNone(cache.get_bone_length("forearm"))

        # 2) Clean observations converge accurately to true bone lengths
        clean = make_clean_pose()
        for _ in range(12):
            cache.observe(clean, norm_in)
        self.assertAlmostEqual(cache.get_bone_length("upper_arm"), 0.30, delta=0.005)
        self.assertAlmostEqual(cache.get_bone_length("forearm"), 0.26, delta=0.005)
        self.assertAlmostEqual(cache.get_bone_length("thigh"), 0.42, delta=0.005)
        self.assertAlmostEqual(cache.get_bone_length("calf"), 0.40, delta=0.005)

        # 3) Foreshortened right forearm (collapsed to 0.13m along +X ray, low conf) is pulled back
        #    toward 0.234m (90% of 0.26m) while preserving exact +X unit direction & translating HandRight!
        collapsed = make_clean_pose()
        collapsed[10] = (0.20 + 0.13, 1.18, 2.10, 0.45)  # WristRight collapsed to 13cm along +X
        collapsed[11] = (0.20 + 0.23, 1.18, 2.10, 0.45)  # HandRight 10cm past wrist
        fixed = cache.constrain(collapsed)
        new_fa = math.dist(fixed[9][:3], fixed[10][:3])
        self.assertGreater(new_fa, 0.20, f"Collapsed forearm should be restored toward 26cm, got {new_fa*100:.1f}cm")
        self.assertAlmostEqual(fixed[10][1], 1.18, delta=1e-5, msg="Limb ray direction Y must be preserved")
        self.assertAlmostEqual(fixed[10][2], 2.10, delta=1e-5, msg="Limb ray direction Z must be preserved")
        self.assertAlmostEqual(math.dist(fixed[10][:3], fixed[11][:3]), 0.10, delta=1e-4, msg="Hand offset must propagate")

        # 4) Ephemeral lifecycle on PlayerSlotState:
        #    reset_transient() preserves session body cache; reset() wipes it completely.
        slot = PlayerSlotState(slot_index=0)
        for _ in range(12):
            slot.body_cache.observe(clean, norm_in)
        self.assertIsNotNone(slot.body_cache.get_bone_length("upper_arm"))
        slot.reset_transient()
        self.assertIsNotNone(slot.body_cache.get_bone_length("upper_arm"), "Transient dropout must preserve session cache")
        slot.reset(reset_identity=True)
        self.assertIsNone(slot.body_cache.get_bone_length("upper_arm"), "Recalibrate/new session must wipe cache")

        # 5) CPU budget check: observe + constrain must run in < 0.5 ms/frame
        t0 = time.perf_counter()
        for _ in range(200):
            cache.observe(clean, norm_in)
            cache.constrain(collapsed)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0
        self.assertLess(avg_ms, 0.5, f"SessionBodyCache exceeded CPU budget: {avg_ms:.3f}ms/frame")

    def test_soft_stereo_depth_fusion_frontal_thrust_lean_and_plain_wall_rejection(self):
        import numpy as np
        from skalitz.kinematics.pose_filters import SkeletonCalibrator
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        # 1) Plain untextured wall patch must be rejected by StereoDepthEngine texture gate
        eng = StereoDepthEngine()
        flat_l = np.full((240, 320), 120, dtype=np.uint8)
        flat_r = np.full((240, 320), 120, dtype=np.uint8)
        res_flat = eng.triangulate_sparse_joints(flat_l, flat_r, {10: (160.0, 120.0, 0.95)})
        self.assertEqual(res_flat, {}, "Untextured plain wall patch must be rejected by stereo texture gate")

        # 2) Coherent frontal arm thrust + forward torso lean smoothly enhance Z depth without popping
        calib = SkeletonCalibrator(target_height_m=1.75, cfg={"baseline_z_m": 2.2, "hip_height_m": 1.0, "depth_gain": 0.78})
        calib.is_calibrated = True
        calib.scale = 1.0
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[2] = (0.0, -0.48, 0.0, 0.95)     # ShoulderCenter
        joints[4] = (0.20, -0.48, 0.0, 0.95)    # ShoulderLeft
        joints[8] = (-0.20, -0.48, 0.0, 0.95)   # ShoulderRight
        joints[10] = (-0.20, -0.25, -0.30, 0.95)  # WristRight reaching forward (-0.234m mono)
        joints[11] = (-0.20, -0.20, -0.38, 0.95)  # HandRight

        # Baseline without stereo arm/lean offset
        out_base = calib.transform(joints, stereo_depths={0: (0.0, 0.0, 2.20, 0.90), 2: (0.0, 0.48, 2.20, 0.90)})
        base_wr_z = out_base[10][2]
        base_sh_z = out_base[8][2]

        # Sustained coherent frontal thrust (stereo measures wrist at 1.75m = -0.45m vs torso 2.20m, diff=-0.216m <= 0.30m)
        # and forward torso lean (shoulders at 2.04m vs hips at 2.20m -> lean = -0.16m)
        stereo_thrust = {
            0: (0.0, 0.0, 2.20, 0.90),
            12: (0.1, 0.0, 2.20, 0.90),
            16: (-0.1, 0.0, 2.20, 0.90),
            2: (0.0, 0.48, 2.04, 0.90),
            4: (0.2, 0.48, 2.04, 0.90),
            8: (-0.2, 0.48, 2.04, 0.90),
            10: (-0.2, 0.25, 1.75, 0.88),
        }
        for _ in range(12):
            out_t = calib.transform(joints, stereo_depths=stereo_thrust)

        # Wrist & Hand must smoothly move closer to camera (smaller Z), and shoulders must reflect forward lean
        self.assertLess(out_t[10][2], base_wr_z - 0.02, "Coherent frontal stereo thrust must bring Wrist Z closer")
        self.assertLess(out_t[11][2], out_base[11][2] - 0.02, "Wrist Z stereo fusion must propagate to Hand Z")
        self.assertLess(out_t[8][2], base_sh_z - 0.02, "Stereo torso lean must bring Shoulder Z closer")

    def test_monocular_room_z_pythagorean_z_recovery_and_low_light_gamma(self):
        import numpy as np
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.engine.tracker import PoseTracker

        cache = SessionBodyCache()
        # 1) Apparent-scale monocular room Z: stepping closer (+20% torso scale) decreases Z smoothly
        p_ref = _make_standing_pose(0.50)
        for _ in range(10):
            z0 = cache.estimate_monocular_room_z(p_ref, base_z=2.20, dt=1.0 / 30.0)
        self.assertAlmostEqual(z0, 2.20, delta=0.03)

        p_close = _make_standing_pose(0.50)
        # Increase torso height by ~25% (hips lower, shoulders higher -> dancer stepped closer)
        p_close[11] = _LM(0.60, 0.30)
        p_close[12] = _LM(0.40, 0.30)
        p_close[23] = _LM(0.58, 0.62)
        p_close[24] = _LM(0.42, 0.62)
        for _ in range(15):
            z_close = cache.estimate_monocular_room_z(p_close, base_z=2.20, dt=1.0 / 30.0)
        self.assertLess(z_close, 2.00, f"Stepping closer on webcam must decrease monocular room Z, got {z_close:.2f}m")
        self.assertGreaterEqual(z_close, 1.75)

        # 2) Pythagorean foreshortening Z-recovery: learn 0.26m forearm, then point straight at camera
        #    (XY foreshortened to 0.10m, MediaPipe underestimates dz=-0.10m while Pythagoras expects -0.24m)
        clean = [(0.0, 1.0, 2.20, 0.95) for _ in range(20)]
        clean[8] = (0.20, 1.48, 2.20, 0.95)
        clean[9] = (0.20, 1.18, 2.20, 0.95)
        clean[10] = (0.20, 0.92, 2.20, 0.95)  # 0.26m forearm
        clean[11] = (0.20, 0.82, 2.20, 0.95)
        for _ in range(12):
            cache.observe(clean, p_ref)

        point = list(clean)
        point[10] = (0.20, 1.08, 2.10, 0.90)  # len_xy=0.10m, dz=-0.10m (underestimated!)
        point[11] = (0.20, 1.04, 2.02, 0.90)
        out_mono = cache.constrain(point, use_monocular_z_recovery=True)
        self.assertLess(out_mono[10][2], 2.08, "Pythagorean Z-recovery must boost underestimated frontal thrust")
        self.assertLess(out_mono[11][2], 2.00, "Pythagorean Z-recovery must propagate to Hand Z")

        # 3) Low-light adaptive gamma LUT brightens dark frames (<65 luma) and skips bright frames
        pt = PoseTracker.__new__(PoseTracker)
        pt._low_light_lut = None
        pt._low_light_gamma = 1.0
        pt._luma_check_counter = 0
        dark = np.full((64, 64, 3), 30, dtype=np.uint8)
        pt._apply_low_light_gamma(dark)
        self.assertGreaterEqual(int(dark[0, 0, 1]), 48, "Dark inference frame must be brightened by low-light gamma LUT")

        pt._luma_check_counter = 15
        bright = np.full((64, 64, 3), 140, dtype=np.uint8)
        pt._apply_low_light_gamma(bright)
        self.assertEqual(int(bright[0, 0, 1]), 140, "Well-lit frame must remain untouched")

        # 4) Spatial Debug Overlay ([D] key) renders gloves, EnergyFactor bar & radar cleanly
        from skalitz.overlay import TrackingOverlay
        ov = TrackingOverlay(show_hud=True)
        self.assertFalse(ov.debug_overlay)
        self.assertTrue(ov.toggle_debug())
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        px_mock = [(320, 240, 0.95) for _ in range(20)]
        px_mock[6], px_mock[7] = (220, 250, 0.90), (200, 270, 0.90)
        px_mock[10], px_mock[11] = (420, 250, 0.95), (440, 270, 0.95)
        out_dbg = ov.draw_spatial_debug(
            canvas,
            kinect_joints=clean,
            body_cache_summary=cache.get_summary(),
            depth_source="STEREO",
            stereo_lean_m=-0.06,
            low_light_gamma=0.72,
            pixel_joints=px_mock,
            camera_pitch_deg=-5.5,
        )
        self.assertEqual(out_dbg.shape, (480, 640, 3))
        self.assertGreater(int(out_dbg.sum()), 0)
        # Verify hand glove region around Right hand (440, 270) was visibly rendered
        self.assertGreater(int(out_dbg[255:285, 425:455].sum()), 0)

    def test_camera_pitch_floor_plane_leveling(self):
        import math
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        # Simulate a TV-mounted camera tilted 12 deg downward: standing vertical body appears tilted
        # toward camera in Z (shoulders closer than ankles/hips)
        tilt = math.radians(12.0)
        calib = SkeletonCalibrator(
            target_height_m=1.75,
            cfg={"baseline_z_m": 2.2, "hip_height_m": 1.0, "depth_gain": 1.0},
        )
        calib.is_calibrated = True
        calib.scale = 1.0

        def _make_tilted_body(pitch_rad):
            # MediaPipe world coords: Y down, Z away; hip at origin (0, 0, 0)
            # Upright body rotated by +pitch_rad (camera tilted down -> shoulders have negative Z)
            j = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
            sh_y, sh_z = -0.50 * math.cos(pitch_rad), -0.50 * math.sin(pitch_rad)
            ank_y, ank_z = 0.85 * math.cos(pitch_rad), 0.85 * math.sin(pitch_rad)
            j[2] = (0.0, sh_y, sh_z, 0.95)         # ShoulderCenter
            j[3] = (0.0, sh_y - 0.22, sh_z, 0.95)  # Head
            j[4] = (0.20, sh_y, sh_z, 0.95)        # ShoulderLeft
            j[8] = (-0.20, sh_y, sh_z, 0.95)       # ShoulderRight
            j[14] = (0.10, ank_y, ank_z, 0.95)     # AnkleLeft
            j[18] = (-0.10, ank_y, ank_z, 0.95)    # AnkleRight
            # Forearm extended straight horizontally forward in world -> angled in tilted camera coords
            j[9] = (-0.20, sh_y, sh_z, 0.95)
            j[10] = (-0.20, sh_y + 0.30 * math.sin(pitch_rad), sh_z - 0.30 * math.cos(pitch_rad), 0.95)
            return j

        tilted = _make_tilted_body(tilt)
        # Feed 25 upright frames so median pitch converges
        out = None
        for _ in range(25):
            out = calib.transform(tilted)

        self.assertLess(abs(calib.camera_pitch_deg + 12.0), 2.5, f"Expected ~-12 deg pitch, got {calib.camera_pitch_deg:.1f}")
        # After leveling, ShoulderCenter and Ankles must be nearly vertical (|dz| < 5cm vs ~28cm raw!)
        ank_z = 0.5 * (out[14][2] + out[18][2])
        self.assertLess(abs(out[2][2] - ank_z), 0.05, f"Body not leveled: sh_z={out[2][2]:.3f}, ank_z={ank_z:.3f}")
        # Orthonormal rotation must preserve exact forearm bone length (0.30m) and level Y elevation
        arm_len = math.dist(out[9][:3], out[10][:3])
        self.assertAlmostEqual(arm_len, 0.30, delta=0.005)
        self.assertLess(abs(out[10][1] - out[9][1]), 0.025, "Forward arm must be leveled horizontally")

    def test_zero_lag_kinematic_lead_and_reversal_brake(self):

        # 1) High-FPS (60 FPS): lead filter must be 100% active and track strictly ahead of 0ms baseline
        dt_60 = 1.0 / 60.0
        s_lead = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=20.0)
        s_base = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)

        lead_x = base_x = 0.0
        for k in range(36):
            x = 1.2 * k * dt_60
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[8] = (0.20, 1.45, 2.0, 0.95)
            pose[9] = (x - 0.25, 1.20, 2.0, 0.95)
            pose[10] = (x - 0.10, 1.10, 2.0, 0.95)
            pose[11] = (x, 1.10, 2.0, 0.95)
            out_l = s_lead.apply(pose, dt=dt_60)
            out_b = s_base.apply(pose, dt=dt_60)
            lead_x = out_l[11][0]
            base_x = out_b[11][0]
        self.assertGreater(s_lead._last_effective_lead_sec, 0.018)
        self.assertGreater(lead_x, base_x + 0.010, f"Lead must advance 60 FPS sweep: lead={lead_x:.3f}, base={base_x:.3f}")

        # 2) Instant reversal at 60 FPS: slew-smoothed lead must brake cleanly without wild overshoot
        # (over 2x 16.7ms frames = 1x 33.3ms Kinect tick, physical deceleration reverses cleanly below peak_x)
        rev_pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        peak_x = 1.2 * 35 * dt_60
        rev_pose[8] = (0.20, 1.45, 2.0, 0.95)
        rev_pose[9] = (peak_x - 0.30, 1.20, 2.0, 0.95)
        rev_pose[10] = (peak_x - 0.15, 1.10, 2.0, 0.95)
        rev_pose[11] = (peak_x - 0.05, 1.10, 2.0, 0.95)
        out_rev1 = s_lead.apply(rev_pose, dt=dt_60)
        self.assertLessEqual(out_rev1[11][0], peak_x + 0.012, "Lead must brake cleanly on 1st 60 FPS reversal tick")
        rev_pose2 = list(rev_pose)
        rev_pose2[10] = (peak_x - 0.20, 1.10, 2.0, 0.95)
        rev_pose2[11] = (peak_x - 0.10, 1.10, 2.0, 0.95)
        out_rev2 = s_lead.apply(rev_pose2, dt=dt_60)
        self.assertLessEqual(out_rev2[11][0], peak_x, "Lead must reverse strictly below peak within 1 Kinect tick (33ms)")

        # 3) Low-FPS (30 FPS real inference): lead must auto-taper to 0ms (zero sawtooth reversals!)
        dt_30 = 1.0 / 30.0
        s_30 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=14.0)
        s_30_base = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)
        for k in range(15):
            x = 1.4 * k * dt_30
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[8] = (0.20, 1.45, 2.0, 0.95)
            pose[9] = (x - 0.25, 1.20, 2.0, 0.95)
            pose[10] = (x - 0.10, 1.10, 2.0, 0.95)
            pose[11] = (x, 1.10, 2.0, 0.95)
            out_30 = s_30.apply(pose, dt=dt_30)
            out_30_b = s_30_base.apply(pose, dt=dt_30)
        self.assertAlmostEqual(s_30._last_effective_lead_sec, 0.0, delta=1e-6)
        self.assertAlmostEqual(out_30[11][0], out_30_b[11][0], delta=1e-5)

    def test_spin_occlusion_inferred_and_leg_guards(self):
        import math
        from skalitz.kinematics.body_cache import SessionBodyCache

        # 1) Side-profile 360-spin: far-side wrist behind torso with low conf must demote to INFERRED (<=0.30)
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        p0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        p0[4] = (-0.04, 1.45, 1.85, 0.90)   # Near shoulder
        p0[8] = (0.04, 1.45, 2.15, 0.80)    # Far shoulder (3D span=0.31m, X span=0.08m -> side-profile!)
        p0[10] = (0.05, 1.20, 2.15, 0.50)   # Far wrist
        s.apply(p0, dt=1.0 / 30.0)

        p1 = list(p0)
        p1[10] = (0.45, 1.20, 2.25, 0.48)   # Occluded hallucinated jump behind torso (z > 2.08)
        out = s.apply(p1, dt=1.0 / 30.0)
        self.assertLessEqual(out[10][3], 0.31, f"Occluded far-side wrist must be demoted to INFERRED, got conf={out[10][3]}")
        self.assertLess(out[10][0], 0.20, "Occluded far-side wrist must coast gently instead of snapping")

        # 2) Post-smoothing Foot Tether clamps detached foot <= 0.24m from ankle
        p2 = list(p0)
        p2[14] = (-0.10, 0.15, 2.0, 0.90)   # AnkleLeft
        p2[15] = (-0.10, 0.15, 2.60, 0.90)  # Detached foot 60cm away
        out_f = s.apply(p2, dt=1.0 / 30.0)
        self.assertLessEqual(math.dist(out_f[14][:3], out_f[15][:3]), 0.245, "Foot tether must clamp ankle->foot <= 24cm")

        # 3) Anatomical Knee Hyperextension Guard pulls backward-bent frontal knee forward
        cache = SessionBodyCache()
        frontal = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        frontal[4] = (-0.18, 1.45, 2.0, 0.95)   # ShoulderLeft
        frontal[8] = (0.18, 1.45, 2.0, 0.95)    # ShoulderRight (facing camera: sh_r.x - sh_l.x = 0.36)
        frontal[12] = (-0.10, 1.00, 2.00, 0.95) # HipLeft
        frontal[13] = (-0.10, 0.55, 2.22, 0.80) # KneeLeft hyperextended +22cm backward (+Z)!
        frontal[14] = (-0.10, 0.10, 2.00, 0.95) # AnkleLeft
        out_k = cache.constrain(frontal)
        self.assertLess(out_k[13][2], 2.15, f"Hyperextended knee Z must be pulled forward, got {out_k[13][2]:.3f}")

    def test_camera_y_tracker_floor_seated_and_occluded_hips(self):
        from skalitz.kinematics.pose_filters import CameraSpaceYTracker

        class _LM:
            def __init__(self, x, y, visibility=0.95):
                self.x, self.y, self.visibility = x, y, visibility

        def _make_norm(sh_y, hip_y, hip_vis=0.95):
            lms = [_LM(0.5, 0.5, 0.95) for _ in range(33)]
            lms[11] = _LM(0.58, sh_y, 0.95)
            lms[12] = _LM(0.42, sh_y, 0.95)
            lms[23] = _LM(0.56, hip_y, hip_vis)
            lms[24] = _LM(0.44, hip_y, hip_vis)
            return lms

        tracker = CameraSpaceYTracker()
        dt = 1.0 / 30.0
        # 1) Establish standing baseline: shoulders=0.25, hips=0.45 (torso_h=0.20 -> 2.5 m/norm)
        standing = _make_norm(0.25, 0.45, hip_vis=0.95)
        for _ in range(5):
            tracker.update(standing, dt=dt)

        # 2) Dancer sits on the floor (Bloody Mary): drop ~0.70m (sh_y=0.53, hip_y=0.73)
        seated = _make_norm(0.53, 0.73, hip_vis=0.90)
        dy_seated = 0.0
        for _ in range(25):
            dy_seated = tracker.update(seated, dt=dt)
        self.assertLess(dy_seated, -0.60, f"Floor-seated drop must exceed old -0.42m cap, got {dy_seated:.2f}m")
        self.assertGreaterEqual(dy_seated, -0.82)

        # 3) Hips become occluded on the floor (hip_vis=0.10): must stay down via shoulder fallback!
        seated_occ = _make_norm(0.53, 0.73, hip_vis=0.10)
        dy_occ = 0.0
        for _ in range(20):
            dy_occ = tracker.update(seated_occ, dt=dt)
        self.assertLess(dy_occ, -0.60, f"Occluded hips on floor must NOT levitate back to standing, got {dy_occ:.2f}m")

    def test_pinhole_room_unprojection_scales_with_fov_and_distance(self):
        from skalitz.kinematics.pose_filters import CameraSpaceXTracker, CameraSpaceYTracker

        class _LM:
            def __init__(self, x, y, visibility=0.95):
                self.x, self.y, self.visibility = x, y, visibility

        def _make_norm(cx, sh_y=0.25, hip_y=0.45):
            lms = [_LM(cx, 0.5, 0.95) for _ in range(33)]
            lms[11] = _LM(cx + 0.06, sh_y, 0.95)
            lms[12] = _LM(cx - 0.06, sh_y, 0.95)
            lms[23] = _LM(cx + 0.05, hip_y, 0.95)
            lms[24] = _LM(cx - 0.05, hip_y, 0.95)
            return lms

        # 1) Wider PS4 Camera FOV vs Webcam FOV at same pixel offset (cx=0.35) & Z=2.2m (safely capped to <= 2.75m)
        tx_ps = CameraSpaceXTracker(cfg={"camera_mode": "pscam"})
        tx_wc = CameraSpaceXTracker(cfg={"camera_mode": "webcam"})
        step_norm = _make_norm(0.35)
        dx_ps = tx_ps.update(step_norm, dt=1.0 / 30.0, room_z_m=2.2)
        dx_wc = tx_wc.update(step_norm, dt=1.0 / 30.0, room_z_m=2.2)
        self.assertGreater(dx_ps, dx_wc, f"PS4 HFOV must map wider meter span than Webcam: ps={dx_ps:.3f}, wc={dx_wc:.3f}")

        # 2) Same angular step at farther distance Z=3.0m produces larger real meter displacement than at Z=1.8m
        tx_near = CameraSpaceXTracker(cfg={"camera_mode": "webcam"})
        tx_far = CameraSpaceXTracker(cfg={"camera_mode": "webcam"})
        dx_near = tx_near.update(step_norm, dt=1.0 / 30.0, room_z_m=1.8)
        dx_far = tx_far.update(step_norm, dt=1.0 / 30.0, room_z_m=3.0)
        self.assertGreater(dx_far, dx_near * 1.20, f"Farther Z must scale pinhole X upward: near={dx_near:.3f}, far={dx_far:.3f}")

        # 3) Vertical pinhole fusion responds cleanly to jumps with room_z_m
        ty = CameraSpaceYTracker(cfg={"camera_mode": "pscam"})
        ty.update(_make_norm(0.50, 0.25, 0.45), dt=1.0 / 30.0, room_z_m=2.2, aspect_ratio=16.0 / 10.0)
        dy_jump = 0.0
        for _ in range(10):
            dy_jump = ty.update(_make_norm(0.50, 0.15, 0.35), dt=1.0 / 30.0, room_z_m=2.2, aspect_ratio=16.0 / 10.0)
        self.assertGreater(dy_jump, 0.15, f"Pinhole Y jump must register clearly, got {dy_jump:.3f}m")

    def test_dynamic_body_roi_crop_and_full_frame_remap(self):
        import numpy as np
        from skalitz.engine.tracker import PoseTracker, _RemappedLandmark

        class _MockSlot:
            def __init__(self, lms):
                self.last_norm_landmarks = lms

        class _MockSeg:
            def __init__(self, arr):
                self._arr = arr
            def numpy_view(self):
                return self._arr

        # Create centered narrow dancer occupying x=[0.42..0.58], y=[0.20..0.80]
        lms = [_RemappedLandmark(0.50, 0.50, 0.0, 0.95, 0.95) for _ in range(33)]
        lms[11] = _RemappedLandmark(0.42, 0.28, 0.0, 0.95, 0.95)
        lms[12] = _RemappedLandmark(0.58, 0.28, 0.0, 0.95, 0.95)
        lms[27] = _RemappedLandmark(0.45, 0.80, 0.0, 0.95, 0.95)
        lms[28] = _RemappedLandmark(0.55, 0.80, 0.0, 0.95, 0.95)
        lms[0] = _RemappedLandmark(0.50, 0.20, 0.0, 0.95, 0.95)

        pt = PoseTracker.__new__(PoseTracker)
        pt.max_players = 1
        pt.cfg = {"dynamic_body_roi_enabled": True}
        pt.slots = [_MockSlot(lms)]
        pt._roi_box = None
        pt._roi_miss_streak = 0

        roi = pt._compute_dynamic_body_roi()
        self.assertIsNotNone(roi, "Centered dancer with wide empty walls must activate Dynamic Body ROI")
        rx0, ry0, rx1, ry1 = roi
        self.assertGreaterEqual(rx1 - rx0, 0.51)
        self.assertLess((rx1 - rx0) * (ry1 - ry0), 0.88)

        # Remapping crop center (0.5, 0.5) must land at exact ROI center in full-frame coords
        crop_lms = [_RemappedLandmark(0.5, 0.5, -0.1, 0.9, 0.9) for _ in range(33)]
        crop_seg = _MockSeg(np.ones((64, 64), dtype=np.float32))
        remapped_lms, remapped_seg = pt._remap_crop_detection(crop_lms, crop_seg, roi)
        self.assertAlmostEqual(remapped_lms[0].x, 0.5 * (rx0 + rx1), delta=1e-4)
        self.assertAlmostEqual(remapped_lms[0].y, 0.5 * (ry0 + ry1), delta=1e-4)

        full_mask = remapped_seg.numpy_view()
        self.assertEqual(full_mask.shape, (pt.MASK_INTERNAL_H, pt.MASK_INTERNAL_W))
        # Outside the ROI crop (left edge x=0), pasted full-frame mask must be 0.0; inside center must be 1.0
        self.assertEqual(float(full_mask[pt.MASK_INTERNAL_H // 2, 0]), 0.0)
        self.assertGreater(float(full_mask[pt.MASK_INTERNAL_H // 2, pt.MASK_INTERNAL_W // 2]), 0.9)

        # 2P mode must NEVER crop
        pt.max_players = 2
        self.assertIsNone(pt._compute_dynamic_body_roi())

    def test_learned_hand_length_and_percussive_fist_to_palm_punch(self):
        import math
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.pose_filters import HandAnchorFilter, AdaptiveSmoother

        # 1) SessionBodyCache learns personal 8.2cm palm-center length and prevents 2cm collapse / 16cm stretch
        cache = SessionBodyCache()
        clean = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        clean[9] = (0.20, 1.25, 2.0, 0.95)    # ElbowRight
        clean[10] = (0.20, 1.00, 2.0, 0.95)   # WristRight
        clean[11] = (0.20, 0.918, 2.0, 0.95)  # HandRight (8.2 cm!)
        for _ in range(12):
            cache.observe(clean)
        learned_h = cache.get_hand_length()
        self.assertIsNotNone(learned_h)
        self.assertAlmostEqual(learned_h, 0.082, delta=0.005)

        collapsed = list(clean)
        collapsed[11] = (0.20, 0.98, 2.0, 0.55)  # Collapsed to 2.0cm during fist-into-palm overlap
        out_c = cache.constrain(collapsed)
        self.assertGreater(math.dist(out_c[10][:3], out_c[11][:3]), 0.055, "BodyCache must restore collapsed hand")

        # 2) HandAnchorFilter & AdaptiveSmoother use learned 8.2cm hand length (not hardcoded 12cm)
        haf = HandAnchorFilter(hand_length=0.12)
        low_conf = list(clean)
        low_conf[11] = (0.20, 0.98, 2.0, 0.30)  # Low conf triggers extrapolation
        out_h = haf.apply(low_conf, learned_hand_length=learned_h)
        self.assertAlmostEqual(math.dist(out_h[10][:3], out_h[11][:3]), 0.082, delta=0.005)

        # 3) Percussive rapid alternating fist-into-palm punches (3.5 Hz, 16cm peak-to-peak, ~1.7 m/s)
        #    must retain >= 80% peak amplitude without low-pass velocity cancellation!
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        peaks_gt, peaks_out = [], []
        for k in range(45):
            # 3.5 Hz triangle/sine punch into opposite palm (amplitude 0.08m -> peak speed ~1.76 m/s)
            px = 0.08 * math.sin(2.0 * math.pi * 3.5 * k * dt)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[9] = (0.25, 1.25, 2.0, 0.95)
            pose[10] = (px + 0.08, 1.10, 1.90, 0.95)
            pose[11] = (px, 1.10, 1.90, 0.95)
            out_s = s.apply(pose, dt=dt, learned_hand_length=learned_h)
            if k >= 10:
                peaks_gt.append(abs(px))
                peaks_out.append(abs(out_s[11][0]))
                # Hand length stays tightly bounded around learned 8.2cm
                hl_live = math.dist(out_s[10][:3], out_s[11][:3])
                self.assertGreaterEqual(hl_live, 0.060)
                self.assertLessEqual(hl_live, 0.110)
        ratio = max(peaks_out) / max(peaks_gt)
        self.assertGreaterEqual(ratio, 0.80, f"Percussive fist-into-palm punch attenuated too much: {ratio:.2f}")

    def test_floor_sweep_bend_plausibility_and_close_to_body_head_waist_swap(self):
        from skalitz.vision.player_reid import is_plausible_human_dancer
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        class _LM:
            def __init__(self, x, y, visibility=0.90, presence=0.90):
                self.x, self.y, self.visibility, self.presence = x, y, visibility, presence

        # 1) Deep floor-sweep bend (Bloody Mary: hips at y=0.26, shoulders down at y=0.71, wrists on floor)
        #    must PASS plausibility instead of dropping as inverted!
        floor_bend = [_LM(0.50, 0.65, 0.80, 0.80) for _ in range(33)]
        floor_bend[0] = _LM(0.50, 0.74, 0.75, 0.75)   # Nose down near floor
        floor_bend[11] = _LM(0.42, 0.71, 0.80, 0.80)  # Left shoulder
        floor_bend[12] = _LM(0.58, 0.71, 0.80, 0.80)  # Right shoulder
        floor_bend[15] = _LM(0.38, 0.90, 0.85, 0.85)  # Left wrist sweeping floor
        floor_bend[16] = _LM(0.62, 0.90, 0.85, 0.85)  # Right wrist sweeping floor
        floor_bend[23] = _LM(0.45, 0.26, 0.65, 0.65)  # Left hip higher than shoulders
        floor_bend[24] = _LM(0.55, 0.26, 0.65, 0.65)  # Right hip higher than shoulders
        ok, _ = is_plausible_human_dancer(floor_bend, w=640, h=480)
        self.assertTrue(ok, "Deep floor-sweep bend (hips above shoulders) must NOT be rejected as inverted")

        # 2) Close-to-body fast Head <-> Waist swap with brief conf dip (0.30) must NOT be stalled in mud
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        p0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        p0[4] = (-0.18, 1.45, 2.0, 0.95)
        p0[8] = (0.18, 1.45, 2.0, 0.95)
        p0[9] = (0.28, 1.45, 1.95, 0.90)
        p0[10] = (0.15, 1.65, 1.92, 0.32)  # Hand pressed against head/hair (conf dipped to 0.32)
        p0[11] = (0.10, 1.72, 1.92, 0.32)
        s.apply(p0, dt=1.0 / 30.0)

        p1 = list(p0)
        p1[10] = (0.15, 1.45, 1.92, 0.32)  # Fast 20cm downward transition toward waist
        p1[11] = (0.10, 1.52, 1.92, 0.32)
        out = s.apply(p1, dt=1.0 / 30.0)
        # Must move promptly (> 10cm, NOT stalled at 4cm by alpha=0.20)
        self.assertLess(out[11][1], 1.62, f"Head->Waist swap stalled when hand conf=0.32: y={out[11][1]:.3f}")

    def test_frontal_hammer_flex_scissor_kicks_and_hybrid_z_recovery(self):
        import math
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        # 1) Hybrid Z-recovery skips arms actively corrected by stereo (skip_z_recovery_joints={10})
        #    while rescuing occluded arms not corrected by stereo!
        cache = SessionBodyCache()
        clean = [(0.0, 1.0, 2.20, 0.95) for _ in range(20)]
        clean[8] = (0.20, 1.48, 2.20, 0.95)
        clean[9] = (0.20, 1.18, 2.20, 0.95)
        clean[10] = (0.20, 0.92, 2.20, 0.95)  # 0.26m forearm
        clean[11] = (0.20, 0.84, 2.20, 0.95)
        for _ in range(12):
            cache.observe(clean)
        flex = list(clean)
        flex[10] = (0.20, 1.08, 2.10, 0.90)  # Foreshortened frontal flex
        flex[11] = (0.20, 1.04, 2.02, 0.90)
        out_rescued = cache.constrain(flex, use_monocular_z_recovery=True, skip_z_recovery_joints=set())
        out_skipped = cache.constrain(flex, use_monocular_z_recovery=True, skip_z_recovery_joints={10})
        self.assertLess(out_rescued[10][2], out_skipped[10][2] - 0.015, "Hybrid fallback must boost un-corrected frontal arm flex")

        # 2) 3x frontal hammer flex (2.8 Hz Z pump, 18cm p2p) + scissor kicks (3.0 Hz Z ankle crossover)
        #    must both retain >= 75% peak Z amplitude without LPF velocity cancellation!
        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        gt_h, out_h, gt_f, out_f = [], [], [], []
        for k in range(50):
            hz = 2.0 - 0.09 * math.sin(2.0 * math.pi * 2.8 * k * dt)
            fz = 2.0 + 0.12 * math.sin(2.0 * math.pi * 3.0 * k * dt)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[9] = (0.20, 1.25, 2.0, 0.95)
            pose[10] = (0.20, 1.15, hz + 0.06, 0.95)
            pose[11] = (0.20, 1.15, hz, 0.95)
            pose[14] = (-0.12, 0.15, fz, 0.95)  # AnkleLeft scissor kick
            pose[15] = (-0.12, 0.10, fz - 0.08, 0.95)
            o = s.apply(pose, dt=dt)
            if k >= 12:
                gt_h.append(abs(hz - 2.0))
                out_h.append(abs(o[11][2] - 2.0))
                gt_f.append(abs(fz - 2.0))
                out_f.append(abs(o[14][2] - 2.0))
        self.assertGreaterEqual(max(out_h) / max(gt_h), 0.75, "Frontal 3x hammer flex Z attenuated too much")
        self.assertGreaterEqual(max(out_f) / max(gt_f), 0.75, "Scissor-kick ankle Z attenuated too much")

    def test_arm_anti_entanglement_prevents_back_arm_theft_and_unswaps(self):
        import math
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        # Frame 0: Left arm behind back (-0.25, 1.15, 2.25), Right arm hammering in front (+0.15, 1.25, 1.80)
        p0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        p0[4] = (-0.18, 1.45, 2.00, 0.95)
        p0[5] = (-0.24, 1.20, 2.18, 0.70)
        p0[6] = (-0.22, 1.12, 2.25, 0.65)
        p0[7] = (-0.20, 1.08, 2.26, 0.65)
        p0[8] = (0.18, 1.45, 2.00, 0.95)
        p0[9] = (0.20, 1.25, 1.90, 0.95)
        p0[10] = (0.12, 1.22, 1.78, 0.95)
        p0[11] = (0.10, 1.20, 1.72, 0.95)
        s.apply(p0, dt=dt)

        # 1) Hidden Left arm loses conf (0.40) and MediaPipe snaps it right onto Right arm!
        p_entangled = list(p0)
        p_entangled[5] = (0.18, 1.25, 1.90, 0.42)
        p_entangled[6] = (0.13, 1.22, 1.79, 0.40)  # Snapped 1cm from Right wrist!
        p_entangled[7] = (0.11, 1.20, 1.73, 0.40)
        out = s.apply(p_entangled, dt=dt)
        # Left arm must stay distinct on its own left anchor (x < -0.15) as INFERRED (conf <= 0.30)
        self.assertLess(out[6][0], -0.15, f"Occluded Left wrist snapped onto Right arm: x={out[6][0]:.3f}")
        self.assertLessEqual(out[6][3], 0.30, "Entangled occluded arm must be marked INFERRED")
        # Right arm must remain crisp & TRACKED
        self.assertGreater(out[10][0], 0.08)
        self.assertGreaterEqual(out[10][3], 0.90)

        # 2) Sudden 1-frame Left<->Right arm swap on fresh smoother must be un-swapped
        s2 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        s2.apply(p0, dt=dt)
        p_swapped = list(p0)
        p_swapped[5], p_swapped[9] = p0[9], p0[5]
        p_swapped[6], p_swapped[10] = p0[10], p0[6]
        p_swapped[7], p_swapped[11] = p0[11], p0[7]
        out2 = s2.apply(p_swapped, dt=dt)
        self.assertLess(out2[6][0], -0.10, "Swapped Left wrist must be restored to left side")
        self.assertGreater(out2[10][0], 0.05, "Swapped Right wrist must be restored to right side")

        # 3) Legitimate clap (both hands high-conf 0.92 converging smoothly) must NOT be blocked
        s3 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        p_pre = list(p0)
        p_pre[5] = (-0.22, 1.22, 1.85, 0.92)
        p_pre[6] = (-0.11, 1.22, 1.78, 0.92)
        p_pre[7] = (-0.08, 1.22, 1.75, 0.92)
        p_pre[9] = (0.22, 1.22, 1.85, 0.92)
        p_pre[10] = (0.11, 1.22, 1.78, 0.92)
        p_pre[11] = (0.08, 1.22, 1.75, 0.92)
        s3.apply(p_pre, dt=dt)
        p_clap = list(p_pre)
        p_clap[6] = (-0.02, 1.22, 1.78, 0.92)
        p_clap[10] = (0.02, 1.22, 1.78, 0.92)
        out3 = s3.apply(p_clap, dt=dt)
        self.assertLess(math.dist(out3[6][:3], out3[10][:3]), 0.14, "Legitimate high-conf clap must NOT be blocked")

        # 4) Fooled high-conf (0.88) double-overlap (BOTH elbow & wrist collapsed onto Right arm!)
        #    must STILL be caught geometrically by shoulder ownership + mirrored to 2D preview!
        s4 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        s4.apply(p0, dt=dt)
        px0 = [(320, 240, 0.95) for _ in range(20)]
        px0[4], px0[5], px0[6], px0[7] = (380, 160, 0.95), (410, 220, 0.90), (400, 270, 0.90), (395, 290, 0.90)
        px0[8], px0[9], px0[10], px0[11] = (260, 160, 0.95), (250, 220, 0.95), (275, 230, 0.95), (285, 235, 0.95)
        s4.apply_pixel(px0, frame_w=640, frame_h=480, dt=dt)

        p_fooled = list(p0)
        p_fooled[5] = (0.19, 1.25, 1.91, 0.88)  # Fooled high conf! Collapsed onto Right elbow
        p_fooled[6] = (0.13, 1.22, 1.79, 0.88)  # Fooled high conf! Collapsed onto Right wrist
        p_fooled[7] = (0.11, 1.20, 1.73, 0.88)
        out4 = s4.apply(p_fooled, dt=dt)
        self.assertLess(out4[6][0], -0.15, "Geometric double-overlap must catch fooled high-conf theft!")
        self.assertLessEqual(out4[6][3], 0.30)

        px_fooled = list(px0)
        px_fooled[5], px_fooled[6], px_fooled[7] = (252, 220, 0.88), (276, 230, 0.88), (286, 235, 0.88)
        out_px = s4.apply_pixel(px_fooled, frame_w=640, frame_h=480, dt=dt)
        self.assertGreater(out_px[6][0], 350, f"2D preview Left wrist must stay separated on left side: px={out_px[6][0]}")

    def test_center_to_side_two_arm_sweeps_and_staccato_braking(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        def _pose(el_l, wr_l, el_r, wr_r, conf=0.95):
            j = [(0.0, 1.0, 2.0, conf) for _ in range(20)]
            j[2] = (0.0, 1.50, 2.0, conf)
            j[4] = (-0.19, 1.50, 2.0, conf)
            j[8] = (0.19, 1.50, 2.0, conf)
            j[5], j[6], j[7] = (*el_l, conf), (*wr_l, conf), (*wr_l, conf)
            j[9], j[10], j[11] = (*el_r, conf), (*wr_r, conf), (*wr_r, conf)
            return j

        # 1) Frontal two-hand chest-center pose opening out to sides (e.g. Thumbs chorus/open/swim)
        #    must NEVER falsely freeze either arm when both arms are visible & on own shoulder sides.
        sm1 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        for _ in range(3):
            sm1.apply(_pose((-0.24, 1.22, 1.95), (-0.22, 0.96, 1.90), (0.24, 1.22, 1.95), (0.22, 0.96, 1.90)), dt=1.0 / 30.0)
        for step in range(8):
            t = max(0.0, (step - 2) / 5.0)
            el_l = (-0.11 - 0.28 * t, 1.26 + 0.16 * t, 1.85)
            wr_l = (-0.05 - 0.55 * t, 1.32 + 0.14 * t, 1.72)
            el_r = (0.11 + 0.28 * t, 1.26 + 0.16 * t, 1.85)
            wr_r = (0.05 + 0.55 * t, 1.32 + 0.14 * t, 1.72)
            out = sm1.apply(_pose(el_l, wr_l, el_r, wr_r), dt=1.0 / 30.0)
            self.assertIsNone(sm1._entangled_arm, f"Chest-center open step={step} falsely froze arm")
            if step >= 3:
                self.assertAlmostEqual(out[6][0], wr_l[0], delta=0.04)
                self.assertAlmostEqual(out[10][0], wr_r[0], delta=0.04)

        # 2) Parallel two-arm center-to-side sweep (e.g. Thumbs pull / across) must NEVER freeze either arm
        sm2 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        for _ in range(3):
            sm2.apply(_pose((-0.16, 1.32, 1.82), (-0.04, 1.34, 1.75), (0.08, 1.32, 1.82), (0.10, 1.34, 1.78)), dt=1.0 / 30.0)
        for step in range(1, 7):
            t = step / 6.0
            el_l = (-0.16 + 0.22 * t, 1.32, 1.82)
            wr_l = (-0.04 + 0.42 * t, 1.34, 1.75)
            el_r = (0.08 + 0.28 * t, 1.32, 1.82)
            wr_r = (0.10 + 0.55 * t, 1.34, 1.78)
            out = sm2.apply(_pose(el_l, wr_l, el_r, wr_r), dt=1.0 / 30.0)
            self.assertIsNone(sm2._entangled_arm, f"Parallel center->side sweep step={step} falsely froze arm")
            if step >= 2:
                self.assertAlmostEqual(out[10][0], wr_r[0], delta=0.04)

        # 3) Fast center-to-side sweep ending in an abrupt staccato stop must brake cleanly (< 1.5cm overshoot)
        for fps in (30.0, 60.0):
            dt = 1.0 / fps
            sm3 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
            for _ in range(5):
                sm3.apply(_pose((-0.30, 1.25, 1.90), (-0.45, 1.25, 1.85), (0.08, 1.25, 1.90), (-0.05, 1.25, 1.85)), dt=dt)
            n_sw = max(3, int(round(0.18 * fps)))
            max_over = 0.0
            for k in range(1, n_sw + 5):
                xr = -0.05 + 0.60 * min(1.0, k / float(n_sw))
                out = sm3.apply(_pose((-0.30, 1.25, 1.90), (-0.45, 1.25, 1.85), (0.19 + (xr - 0.19) * 0.45, 1.25, 1.90), (xr, 1.25, 1.85)), dt=dt)
                if k > n_sw:
                    max_over = max(max_over, out[10][0] - xr)
            self.assertLess(max_over, 0.015, f"Staccato stop overshoot too high at {fps} FPS: {max_over*100:.2f}cm")

    def test_coherent_rhythmic_taps_and_continuous_online_learning(self):
        import math
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        # 1) 2-frame coherent rhythmic velocity: repeated 3 Hz rhythmic punch/tap (9cm amp, ~1.7 m/s peak,
        #    above the 0.85 m/s slow-move band) must retain >= 80% amplitude across beats 2..6,
        #    while 15 Hz alternating stationary jitter (+-1.5cm) stays strongly damped!
        s_tap = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        beat_peaks_out = []
        for k in range(60):
            dy = 0.090 * math.sin(2.0 * math.pi * 3.0 * k * dt)
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[9] = (0.20, 1.25, 2.0, 0.95)
            pose[10] = (0.15, 1.10 + dy, 1.90, 0.95)
            pose[11] = (0.10, 1.05 + dy, 1.88, 0.95)
            o = s_tap.apply(pose, dt=dt)
            if k >= 20:
                beat_peaks_out.append(abs(o[11][1] - 1.05))
        self.assertGreaterEqual(max(beat_peaks_out) / 0.090, 0.80, "Repeated rhythmic punches must not decay on beats 2..6")

        # 15 Hz alternating stationary jitter (+-1.5cm every frame) must be heavily damped (< 55% amplitude)
        s_jit = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        jit_out = []
        for k in range(30):
            jx = 0.015 if (k % 2 == 0) else -0.015
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[9] = (0.25, 1.25, 1.92, 0.95)
            pose[10] = (0.15, 1.10, 1.90, 0.95)
            pose[11] = (0.10 + jx, 1.05, 1.88, 0.95)
            o = s_jit.apply(pose, dt=dt)
            if k >= 10:
                jit_out.append(abs(o[11][0] - 0.10))
        self.assertLess(max(jit_out), 0.009, f"15 Hz alternating jitter leaked through: {max(jit_out)*100:.2f}cm")

        # 2) Continuous online learning: SessionBodyCache keeps refining gently past 200 samples
        cache = SessionBodyCache()
        p_init = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        p_init[9] = (0.20, 1.25, 2.0, 0.95)
        p_init[10] = (0.20, 1.00, 2.0, 0.95)  # 0.25m forearm
        for _ in range(210):
            cache.observe(p_init)
        val_210 = cache.get_bone_length("forearm")
        p_refined = list(p_init)
        p_refined[10] = (0.20, 0.98, 2.0, 0.95)  # 0.27m forearm (+8%, within +-16% continuous band)
        for _ in range(150):
            cache.observe(p_refined)
        val_360 = cache.get_bone_length("forearm")
        self.assertGreater(val_360, val_210 + 0.005, "Continuous online learning must keep refining past 200 samples")

    def test_adaptive_smoother_rejects_single_frame_energy_spike_at_low_infer_fps(self):
        """A slow 25 Hz inference tick must not turn one bad hand landmark into a hit."""
        import math

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 25.0
        pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        pose[8] = (0.20, 1.45, 2.0, 0.95)
        pose[9] = (0.20, 1.20, 2.0, 0.95)
        pose[10] = (0.20, 1.00, 2.0, 0.95)
        pose[11] = (0.20, 0.90, 2.0, 0.95)
        stable = s.apply(pose, dt=dt)

        spike = list(pose)
        spike[11] = (0.20, 1.55, 2.0, 0.95)  # 16.25 m/s raw false landmark jump
        filtered = s.apply(spike, dt=dt)
        hand_step = math.dist(filtered[11][:3], stable[11][:3])

        # The unconfirmed limb gate is 6 m/s, i.e. <= 24 cm input movement at 25 Hz.
        # The smoother can only reduce this further; without the guard this became
        # a high-g CurrentEnergyFactor spike.
        self.assertLessEqual(hand_step, 0.24, f"single-frame hand spike leaked {hand_step:.3f}m")

    def test_floor_plane_lock_jump_takeoff_and_baseline_stability(self):
        """Floor-Plane Lock captures full athletic jumps (>0.35m) via ankle takeoff without baseline drift."""
        from types import SimpleNamespace
        from skalitz.kinematics.pose_filters import CameraSpaceYTracker

        def _make_norm(sh_y, hip_y, ank_y):
            lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
            lms[11].y = sh_y
            lms[12].y = sh_y
            lms[23].y = hip_y
            lms[24].y = hip_y
            lms[27].y = ank_y
            lms[28].y = ank_y
            return lms

        tracker = CameraSpaceYTracker(cfg={"floor_plane_lock_enabled": True})
        floor_y = 0.88
        dt = 1.0 / 30.0
        # Establish neutral standing baseline (torso_h = 0.25 -> ~2.0 m/norm)
        for _ in range(5):
            tracker.update(_make_norm(0.30, 0.55, floor_y), dt=dt, floor_y_norm=floor_y)
        base_before = tracker.base_hip_y

        # Jump UP by 0.21 norm (~0.42m) with both ankles lifting cleanly off floor_y
        peak_dy = 0.0
        for _ in range(6):
            dy = tracker.update(_make_norm(0.09, 0.34, floor_y - 0.21), dt=dt, floor_y_norm=floor_y)
            peak_dy = max(peak_dy, dy)
        self.assertGreater(peak_dy, 0.35, f"Floor-Plane Lock must unlock full athletic jump (>0.35m), got {peak_dy:.3f}m")
        self.assertAlmostEqual(tracker.base_hip_y, base_before, delta=1e-4, msg="Airborne jump must never drift baseline")

    def test_spin_360_continuity_prevents_back_turn_arm_flip(self):
        """360-degree shoulder yaw spin activates spin_active and prevents sudden Left<->Right arm swap."""
        import math

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0

        def _pose_at_yaw(yaw_rad, swap_arms=False):
            p = [(0.0, 0.0, 2.0, 0.95) for _ in range(20)]
            r_sh = 0.18
            # Left shoulder at -cos, right shoulder at +cos
            p[4] = (-r_sh * math.cos(yaw_rad), 0.45, 2.0 - r_sh * math.sin(yaw_rad), 0.95)
            p[8] = (r_sh * math.cos(yaw_rad), 0.45, 2.0 + r_sh * math.sin(yaw_rad), 0.95)
            # Arms held cleanly apart on each side
            l_el = (-0.28 * math.cos(yaw_rad), 0.25, 2.0 - 0.28 * math.sin(yaw_rad), 0.90)
            l_wr = (-0.34 * math.cos(yaw_rad), 0.10, 2.0 - 0.34 * math.sin(yaw_rad), 0.90)
            l_hd = (-0.36 * math.cos(yaw_rad), 0.02, 2.0 - 0.36 * math.sin(yaw_rad), 0.90)
            r_el = (0.28 * math.cos(yaw_rad), 0.25, 2.0 + 0.28 * math.sin(yaw_rad), 0.90)
            r_wr = (0.34 * math.cos(yaw_rad), 0.10, 2.0 + 0.34 * math.sin(yaw_rad), 0.90)
            r_hd = (0.36 * math.cos(yaw_rad), 0.02, 2.0 + 0.36 * math.sin(yaw_rad), 0.90)
            if swap_arms:
                p[5], p[6], p[7] = r_el, r_wr, r_hd
                p[9], p[10], p[11] = l_el, l_wr, l_hd
            else:
                p[5], p[6], p[7] = l_el, l_wr, l_hd
                p[9], p[10], p[11] = r_el, r_wr, r_hd
            return p

        # Spin rapidly through side profile (~5 rad/s)
        for step in range(8):
            s.apply(_pose_at_yaw(step * 0.17), dt=dt)
        self.assertTrue(s._last_spin_active, "Rapid shoulder rotation must activate 360-spin continuity")

        # Inject sudden MediaPipe Left<->Right arm swap right during the spin
        prev_l_wr = s.prev_joints[6]
        out = s.apply(_pose_at_yaw(8 * 0.17, swap_arms=True), dt=dt)
        self.assertTrue(s._last_tick_swapped, "360-spin continuity must catch and un-swap back-turn arm flip")
        self.assertLess(math.dist(out[6][:3], prev_l_wr[:3]), 0.15, "Un-swapped left wrist must stay continuous")

    def test_roi_body_backlight_lut_lifts_dark_dancer_without_clipping_window(self):
        """Body-ROI backlight LUT brightens dark dancer against bright window while staying no-op in balanced light."""
        from types import SimpleNamespace
        import numpy as np
        from skalitz.engine.tracker import PoseTracker

        tracker = PoseTracker.__new__(PoseTracker)
        tracker.max_players = 1
        tracker._active_roi_box = None
        tracker._luma_check_counter = 0
        tracker._low_light_gamma = 1.0
        tracker._low_light_backlit = False
        tracker._low_light_lut = None

        # Place dancer landmarks in the center box [0.35..0.65, 0.25..0.85]
        lms = [SimpleNamespace(x=0.50, y=0.55, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        lms[11].x, lms[11].y = 0.40, 0.35
        lms[12].x, lms[12].y = 0.60, 0.35
        lms[23].x, lms[23].y = 0.42, 0.60
        lms[24].x, lms[24].y = 0.58, 0.60
        lms[25].x, lms[25].y = 0.42, 0.80
        lms[26].x, lms[26].y = 0.58, 0.80
        tracker.slots = [SimpleNamespace(last_norm_landmarks=lms)]

        # 1) Backlit frame: bright 235 window background, dark 34 dancer silhouette in center
        backlit = np.full((240, 320, 3), 235, dtype=np.uint8)
        backlit[60:200, 110:210] = 34
        out = tracker._apply_low_light_gamma(backlit.copy())
        self.assertIsNotNone(tracker._low_light_lut, "Backlit dancer must activate Body-ROI anti-backlight LUT")
        self.assertGreater(float(out[100:160, 140:180, 1].mean()), 58.0, "Backlit dancer shadows must be lifted")
        self.assertLess(float(out[10:40, 10:40, 1].mean()), 252.0, "Highlight roll-off must prevent full white clip")

        # 2) Well-lit balanced room: LUT must reset to None (zero CPU overhead)
        tracker._luma_check_counter = 0
        tracker._low_light_gamma = 1.0
        tracker._low_light_lut = None
        balanced = np.full((240, 320, 3), 130, dtype=np.uint8)
        tracker._apply_low_light_gamma(balanced.copy())
        self.assertIsNone(tracker._low_light_lut, "Well-lit balanced scene must keep LUT disabled (0ms)")

    def test_anatomical_jerk_sharp_attack_boosts_coherent_snap_not_isolated_twitch(self):
        """Coherent elbow+wrist snap leaving rest gets faster 1st-frame response than an isolated low-conf twitch."""
        dt = 1.0 / 30.0
        base_pose = [(0.0, 0.0, 2.0, 0.95) for _ in range(20)]
        base_pose[8] = (0.20, 0.45, 2.0, 0.95)
        base_pose[9] = (0.20, 0.20, 2.0, 0.95)
        base_pose[10] = (0.20, 0.00, 2.0, 0.95)
        base_pose[11] = (0.20, -0.10, 2.0, 0.95)

        # Case A: Coherent sharp snap (elbow + wrist accelerate together in +X at 1.65 m/s)
        s_coh = AdaptiveSmoother(base_alpha=0.55, alpha_fast=0.92)
        for _ in range(6):
            s_coh.apply(base_pose, dt=dt)
        snap_pose = list(base_pose)
        snap_pose[9] = (0.225, 0.20, 2.0, 0.95)   # elbow moves +0.75 m/s in +X
        snap_pose[10] = (0.255, 0.00, 2.0, 0.95)  # wrist moves +1.65 m/s in +X (jerk ~ 1485 m/s^3)
        snap_pose[11] = (0.255, -0.10, 2.0, 0.95)
        out_coh = s_coh.apply(snap_pose, dt=dt)

        # Case B: Isolated noisy twitch (same wrist jump, stationary elbow, weak conf 0.50)
        s_noise = AdaptiveSmoother(base_alpha=0.55, alpha_fast=0.92)
        for _ in range(6):
            s_noise.apply(base_pose, dt=dt)
        twitch_pose = list(base_pose)
        twitch_pose[10] = (0.255, 0.00, 2.0, 0.50)
        twitch_pose[11] = (0.255, -0.10, 2.0, 0.50)
        out_noise = s_noise.apply(twitch_pose, dt=dt)

        step_coh = out_coh[10][0] - base_pose[10][0]
        step_noise = out_noise[10][0] - base_pose[10][0]
        self.assertGreater(
            step_coh, step_noise * 1.45,
            f"Coherent anatomical sharp attack ({step_coh:.4f}m) must open far faster than isolated twitch ({step_noise:.4f}m)",
        )

    def test_ps4_exclusive_depth_gate_arm_rescue_stereo_pitch_and_velocity_lead(self):
        """PS4 Camera exclusives: cached depth-gated mask, occluded arm rescue, stereo auto-pitch, and 60 FPS lead."""
        from types import SimpleNamespace
        import numpy as np
        from skalitz.vision.stereo_matcher import StereoDepthEngine
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        # 1) Velocity-Lead activates ONLY on PS4 Camera @ >= 50 FPS (0 ms on webcam / phone_cam)
        slot_ps4 = PlayerSlotState(0, cfg={"camera_mode": "pscam", "pscam_preset": "1280x800 @ 60 FPS"})
        slot_web = PlayerSlotState(0, cfg={"camera_mode": "webcam", "webcam_preset": "640x480 @ 30 FPS"})
        self.assertAlmostEqual(slot_ps4.smoother.latency_lead_sec, 0.014, delta=1e-4)
        self.assertAlmostEqual(slot_web.smoother.latency_lead_sec, 0.0, delta=1e-6)

        # 2) Metric Stereo Auto-Pitch tilts camera_pitch_rad toward true dual-sensor slope
        cal = SkeletonCalibrator(target_height_m=1.75)
        upright = [(0.0, 0.0, 2.0, 0.95) for _ in range(20)]
        upright[0] = (0.0, 0.0, 2.0, 0.95)
        upright[2] = (0.0, -0.50, 2.0, 0.95)
        upright[3] = (0.0, -0.75, 2.0, 0.95)
        upright[4] = (-0.20, -0.50, 2.0, 0.95)
        upright[8] = (0.20, -0.50, 2.0, 0.95)
        upright[14] = (-0.12, 0.85, 2.0, 0.95)
        upright[18] = (0.12, 0.85, 2.0, 0.95)
        # Simulate TV-mounted PS4 Camera tilted downward ~12 deg: ankles farther (+0.28m Z) than shoulders
        stereo_tilted = {
            2: (0.0, 0.55, 2.00, 0.90),
            4: (-0.20, 0.55, 2.00, 0.90),
            8: (0.20, 0.55, 2.00, 0.90),
            14: (-0.12, -0.75, 2.28, 0.90),
            18: (0.12, -0.75, 2.28, 0.90),
        }
        for _ in range(16):
            cal.observe_camera_pitch(upright, stereo_depths=stereo_tilted)
        self.assertLess(cal.camera_pitch_deg, -4.0, f"Stereo Auto-Pitch must converge to downward tilt, got {cal.camera_pitch_deg:.2f} deg")

        # 3) Dual-Eye Occluded Arm Rescue recovers Z of a degraded-visibility wrist (conf=0.35)
        eng = StereoDepthEngine()
        rng = np.random.default_rng(42)
        tex_r = rng.integers(30, 220, size=(400, 640), dtype=np.uint8)
        # Shift a textured arm patch at Z=1.8m -> disp = (fx * B) / Z
        eng.calibrator.update_resolution(640, 400)
        disp_arm = int(round((eng.calibrator.fx * eng.baseline_m) / 1.80))
        tex_l = np.zeros_like(tex_r)
        tex_l[:, disp_arm:] = tex_r[:, :-disp_arm]
        joints_2d = {10: (300.0, 200.0, 0.35)}  # Degraded primary-eye visibility right wrist
        rescued = eng.rescue_occluded_arm_depth(tex_l, tex_r, joints_2d, existing_depths={}, parent_z_m=1.95)
        self.assertIn(10, rescued, "Occluded wrist with conf=0.35 must be rescued via secondary eye")
        self.assertAlmostEqual(rescued[10][2], 1.80, delta=0.12)

        # 4) Cached Depth-Gated Background Mask reuses cache across cadence ticks and carves far clutter
        bg1 = eng.compute_confirmed_background_mask_cached(tex_l, tex_r, player_z_m=1.80, cadence=4)
        bg2 = eng.compute_confirmed_background_mask_cached(tex_l, tex_r, player_z_m=1.80, cadence=4)
        self.assertIsNotNone(bg1)
        self.assertIs(bg1, bg2, "Cadenced background mask must reuse cached array on intermediate ticks")

        # Verify _build_exact_player_mask removes external background clutter WITHOUT poking holes inside torso
        seg_prob = np.zeros((240, 320), dtype=np.float32)
        seg_prob[40:200, 120:200] = 0.90  # Dancer core
        seg_prob[60:180, 20:122] = 0.85   # Background chair touching dancer's edge
        fake_bg = np.zeros((240, 320), dtype=np.uint8)
        fake_bg[50:190, 15:110] = 255     # Stereo confirmed far background chair (external)
        fake_bg[100:130, 145:175] = 255   # False SGBM noise square right in the middle of a solid shirt!
        lms = [SimpleNamespace(x=0.50, y=0.50, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        seg_obj = SimpleNamespace(numpy_view=lambda: seg_prob)
        anat_torso = np.zeros((240, 320), dtype=np.uint8)
        anat_torso[45:195, 128:192] = 255
        mask_out = slot_ps4._build_exact_player_mask(
            seg_mask_obj=seg_obj,
            norm_lm=lms,
            mw=320,
            mh=240,
            build_body_mask_fn=lambda *a, **k: anat_torso.copy(),
            stereo_bg_mask=fake_bg,
        )
        self.assertGreater(int(np.count_nonzero(mask_out[80:160, 130:190])), 2000, "Dancer core must stay intact")
        self.assertEqual(
            int(np.count_nonzero(mask_out[100:130, 145:175])), 30 * 30,
            "SGBM noise square inside torso must NEVER poke an empty square hole inside the dancer silhouette",
        )
        self.assertEqual(int(np.count_nonzero(mask_out[80:160, 25:80])), 0, "Confirmed background chair must be carved out")

    def test_arm_surgery_optical_flow_unswap_and_blur_assist(self):
        """Surgery 1: Forward-backward PyrLK optical flow un-swaps Left<->Right wrists and assists low-conf blur."""
        from types import SimpleNamespace
        import numpy as np
        from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker

        rng = np.random.default_rng(7)
        # Create textured 240x320 frames so PyrLK tracks distinct wrist patches reliably
        f0 = np.full((240, 320, 3), 20, dtype=np.uint8)
        patch_l = rng.integers(60, 240, size=(36, 36, 3), dtype=np.uint8)
        patch_r = rng.integers(60, 240, size=(36, 36, 3), dtype=np.uint8)
        # Frame 0: left wrist at x=96 (0.30), right wrist at x=224 (0.70), y=120 (0.50)
        f0[102:138, 78:114] = patch_l
        f0[102:138, 206:242] = patch_r

        # Frame 1: left patch moves slightly left (-6px -> 90), right patch moves slightly right (+6px -> 230)
        f1 = np.full((240, 320, 3), 20, dtype=np.uint8)
        f1[102:138, 72:108] = patch_l
        f1[102:138, 212:248] = patch_r

        def _make_norm(lx, ly, lconf, rx, ry, rconf):
            lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
            lms[11].x, lms[12].x = 0.40, 0.60
            lms[15] = SimpleNamespace(x=lx, y=ly, z=0.0, visibility=lconf, presence=lconf)
            lms[16] = SimpleNamespace(x=rx, y=ry, z=0.0, visibility=rconf, presence=rconf)
            return lms

        def _make_joints(l_x, r_x, lconf=0.90, rconf=0.90):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[4] = (-0.20, 1.40, 2.0, 0.95)
            j[8] = (0.20, 1.40, 2.0, 0.95)
            j[5], j[6], j[7] = (l_x, 1.20, 2.0, lconf), (l_x, 1.05, 2.0, lconf), (l_x, 0.95, 2.0, lconf)
            j[9], j[10], j[11] = (r_x, 1.20, 2.0, rconf), (r_x, 1.05, 2.0, rconf), (r_x, 0.95, 2.0, rconf)
            return j

        # 1A) Seed frame 0, then inject SWAPPED MediaPipe wrists on frame 1 -> PyrLK must un-swap!
        trk = WristOpticalFlowTracker()
        trk.refine(f0, _make_norm(96 / 320.0, 0.5, 0.9, 224 / 320.0, 0.5, 0.9), _make_joints(-0.35, 0.35))
        swapped_norm = _make_norm(230 / 320.0, 0.5, 0.85, 90 / 320.0, 0.5, 0.85)
        swapped_j = _make_joints(0.38, -0.38)
        out1 = trk.refine(f1, swapped_norm, swapped_j)
        self.assertTrue(trk.last_optical_unswapped, "PyrLK optical flow must catch and un-swap inverted wrists")
        self.assertLess(out1[6][0], 0.0, "Un-swapped Left wrist must return to negative X side")
        self.assertGreater(out1[10][0], 0.0, "Un-swapped Right wrist must return to positive X side")

        # 1B) Motion-blur assist: right patch moves +10px in image (224->234), MediaPipe stays stale at 224 with conf=0.22
        trk2 = WristOpticalFlowTracker()
        trk2.refine(f0, _make_norm(96 / 320.0, 0.5, 0.9, 224 / 320.0, 0.5, 0.9), _make_joints(-0.35, 0.35))
        f2 = np.full((240, 320, 3), 20, dtype=np.uint8)
        f2[102:138, 78:114] = patch_l
        f2[102:138, 216:252] = patch_r  # +10px in +X image -> negative delta in Kinect X
        blur_norm = _make_norm(96 / 320.0, 0.5, 0.9, 224 / 320.0, 0.5, 0.22)
        blur_j = _make_joints(-0.35, 0.35, lconf=0.90, rconf=0.22)
        out2 = trk2.refine(f2, blur_norm, blur_j)
        self.assertIn("right", trk2.last_assisted_sides, "Low-conf blurred wrist must receive PyrLK optical assist")
        self.assertLess(out2[10][0], 0.34, "Assisted right wrist must follow real image motion")

    def test_arm_surgery_two_bone_ik_fixes_broken_and_flipped_elbow_only(self):
        """Surgery 2: 2-Bone Arm IK fixes flipped/collapsed elbows preserving Wrist, leaves healthy elbows untouched."""
        import math
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.arm_surgery import ArmTwoBoneIKSolver

        cache = SessionBodyCache()
        # Teach upper_arm = 0.30m and forearm = 0.26m (right arm bent downward-outward)
        sh = (0.20, 1.40, 2.00, 0.95)
        el_healthy = (0.44, 1.22, 2.00, 0.95)   # dist(sh, el) = hypot(0.24, -0.18) = 0.30m
        wr = (0.44, 1.48, 2.00, 0.95)           # dist(el, wr) = 0.26m
        hd = (0.44, 1.58, 2.00, 0.95)
        clean_pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        clean_pose[8], clean_pose[9], clean_pose[10], clean_pose[11] = sh, el_healthy, wr, hd
        for _ in range(12):
            cache.observe(clean_pose)

        ik = ArmTwoBoneIKSolver()
        # 1) Healthy elbow: pole vector learned, elbow position 100% untouched
        out_healthy = ik.solve(clean_pose, cache)
        self.assertEqual(ik.last_solved_sides, ())
        self.assertEqual(out_healthy[9][:3], el_healthy[:3])

        # 2) Flipped/collapsed elbow (MediaPipe folds elbow upward/inward into chest)
        broken_pose = list(clean_pose)
        broken_pose[9] = (0.24, 1.55, 2.00, 0.45)  # wrong side of S->W line + wrong lengths!
        out_fixed = ik.solve(broken_pose, cache)
        self.assertIn("right", ik.last_solved_sides)
        # Wrist and hand must remain untouched
        self.assertEqual(out_fixed[10][:3], wr[:3])
        self.assertEqual(out_fixed[11][:3], hd[:3])
        # Elbow must be pulled back close to healthy outward-downward anatomical position
        self.assertLess(
            math.dist(out_fixed[9][:3], el_healthy[:3]),
            math.dist(broken_pose[9][:3], el_healthy[:3]) * 0.30,
            "2-Bone IK must pull flipped/collapsed elbow back onto the natural anatomical triangle",
        )

        # 3) Intentional high-confidence elbow rotation (e.g. circular arm sweep / rapid flex) must NEVER deadlock!
        el_up = (0.20, 1.70, 2.00, 0.85)       # elbow raised upward (dist=0.30m)
        wr_up = (0.46, 1.70, 2.00, 0.90)       # forearm horizontal (dist=0.26m)
        up_pose = list(clean_pose)
        up_pose[9], up_pose[10] = el_up, wr_up
        out_up = ik.solve(up_pose, cache)
        self.assertEqual(ik.last_solved_sides, (), "High-confidence intentional elbow rotation must never deadlock IK")
        self.assertEqual(out_up[9][:3], el_up[:3])

    def test_debug_overlay_renders_spatial_guides_without_face_ptz(self):
        """Debug overlay ([D]) renders spatial guides cleanly after Auto-Frame FaceFollowPTZ removal."""
        import numpy as np
        from skalitz.overlay import TrackingOverlay

        ov = TrackingOverlay(show_hud=True)
        ov.debug_overlay = True
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        out = ov.draw_spatial_debug(
            canvas,
            video_rect=(0, 0, 640, 480),
        )
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertGreater(int(out.sum()), 0, "Spatial debug overlay must still draw framing & HUD guides")

    def test_buscando_tracking_fixes_xy_ceiling_adaptive_roi_and_sgbm_backoff(self):
        """Verifies Buscando diagnosis fixes: physical XY accel ceiling, adaptive 320->384->480 recovery + Auto-ROI, and SGBM CPU backoff."""
        from types import SimpleNamespace
        import numpy as np
        from skalitz.engine.tracker import PoseTracker
        from skalitz.engine.player_slot import PlayerSlotState

        # 1) Physical XY coherent acceleration ceiling (~12.7g = 125 m/s^2) blocks 35g snaps while preserving real 8g punches
        dt = 1.0 / 30.0
        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)
        p_rest = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        p_rest[8] = (0.20, 1.45, 2.0, 0.95)
        p_rest[9] = (0.35, 1.25, 2.0, 0.95)
        p_rest[10] = (0.45, 1.15, 2.0, 0.95)
        p_rest[11] = (0.52, 1.15, 2.0, 0.95)
        prev_out = sm.apply(p_rest, dt=dt)
        prev_out = sm.apply(p_rest, dt=dt)
        # Build a 2-frame coherent fast snap exceeding 25g (250 m/s^2)
        p_fast1 = list(p_rest)
        p_fast1[9] = (0.48, 1.25, 2.0, 0.95)
        p_fast1[10] = (0.62, 1.15, 2.0, 0.95)
        p_fast1[11] = (0.69, 1.15, 2.0, 0.95)
        out1 = sm.apply(p_fast1, dt=dt)
        v1 = (out1[10][0] - prev_out[10][0]) / dt
        p_fast2 = list(p_fast1)
        p_fast2[9] = (0.65, 1.25, 2.0, 0.95)
        p_fast2[10] = (0.98, 1.15, 2.0, 0.95)  # +0.36m in 33ms -> raw ~10.8 m/s (huge spike)
        p_fast2[11] = (1.06, 1.15, 2.0, 0.95)
        out2 = sm.apply(p_fast2, dt=dt)
        v2 = (out2[10][0] - out1[10][0]) / dt
        acc_xy_g = abs(v2 - v1) / dt / 9.81
        self.assertLessEqual(
            acc_xy_g,
            18.4,
            f"Physical XY coherent accel ceiling must cap impossible bursts <= ~17.8g, got {acc_xy_g:.1f}g",
        )

        # 2) Adaptive 1P width recovers 320 -> 384 -> 480 under realistic 26ms / 23ms load + auto-enables Dynamic Body ROI
        tr = PoseTracker.__new__(PoseTracker)
        tr.max_players = 1
        tr.INFER_MAX_W = 640
        tr.cfg = {"dynamic_body_roi_enabled": False}
        tr._adaptive_infer_enabled = True
        tr._ADAPTIVE_WIDTH_TIERS = (640, 480, 384, 320)
        tr._adaptive_tier_idx = 3  # Trapped at 320px
        tr._infer_ms_ema = 26.0
        tr._slow_streak = 0
        tr._fast_streak = 0
        tr._roi_miss_streak = 0
        tr._roi_box = None

        # Create realistic centered dancer landmarks for ROI test
        lm_mock = [SimpleNamespace(x=0.50, y=0.50, visibility=0.95, presence=0.95) for _ in range(33)]
        lm_mock[0] = SimpleNamespace(x=0.50, y=0.22, visibility=0.95, presence=0.95)
        lm_mock[11] = SimpleNamespace(x=0.42, y=0.35, visibility=0.95, presence=0.95)
        lm_mock[12] = SimpleNamespace(x=0.58, y=0.35, visibility=0.95, presence=0.95)
        lm_mock[27] = SimpleNamespace(x=0.45, y=0.82, visibility=0.95, presence=0.95)
        lm_mock[28] = SimpleNamespace(x=0.55, y=0.82, visibility=0.95, presence=0.95)
        tr.slots = [SimpleNamespace(last_norm_landmarks=lm_mock)]

        # By default (dynamic_body_roi_enabled=False), static full-frame is preserved even at tier 3
        # so moving crops never disrupt MediaPipe RunningMode.VIDEO's internal tracker
        self.assertIsNone(tr._compute_dynamic_body_roi())
        # When explicitly opted-in via dynamic_body_roi_enabled=True, ROI zooms cleanly around the dancer
        tr.cfg["dynamic_body_roi_enabled"] = True
        roi_opt = tr._compute_dynamic_body_roi()
        self.assertIsNotNone(roi_opt)
        self.assertLess(roi_opt[2] - roi_opt[0], 0.90)
        tr.cfg["dynamic_body_roi_enabled"] = False

        # Under 23.0ms CPU load (< 24.5ms threshold), 320px must recover to 384px in 30 frames
        tr._infer_ms_ema = 23.0
        for _ in range(32):
            w_cur = tr._update_adaptive_infer_width(23.0)
        self.assertEqual(w_cur, 384, f"320px must recover to 384px at 23ms CPU, got {w_cur}")

        # Under 19.0ms CPU load (< 20.5ms threshold), 384px must recover to 480px once EMA settles + 30 streak frames
        for _ in range(42):
            w_cur = tr._update_adaptive_infer_width(19.0)
        self.assertEqual(w_cur, 480, f"384px must recover to 480px at 19ms CPU, got {w_cur}")

        # At tier 0 (640px) with dynamic_body_roi_enabled=False, ROI stays off (full frame)
        tr._adaptive_tier_idx = 0
        self.assertIsNone(tr._compute_dynamic_body_roi())

        # 3) SGBM Depth-Gate CPU backoff: cadence stretches at >26ms and pauses at >30ms
        recorded_cadences = []

        class _DummyStereo:
            class _Calib:
                def rectify(self, l, r):
                    return l, r

            calibrator = _Calib()

            def triangulate_sparse_joints(self, rl, rr, j2d, primary_eye="right"):
                return {j: (0.0, 0.0, 2.1, 0.90) for j in (0, 1, 2, 4, 8, 12, 16)}

            def compute_confirmed_background_mask_cached(self, rl, rr, **kwargs):
                recorded_cadences.append(kwargs.get("cadence"))
                return None

        slot = PlayerSlotState(slot_index=0, cfg={"stereo_depth_gate_enabled": True, "stereo_depth_gate_cadence": 6, "entry_confirm_frames": 1})
        world_lm = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        world_lm[11] = SimpleNamespace(x=-0.18, y=-0.35, z=0.0, visibility=0.95, presence=0.95)
        world_lm[12] = SimpleNamespace(x=0.18, y=-0.35, z=0.0, visibility=0.95, presence=0.95)
        world_lm[23] = SimpleNamespace(x=-0.12, y=0.05, z=0.0, visibility=0.95, presence=0.95)
        world_lm[24] = SimpleNamespace(x=0.12, y=0.05, z=0.0, visibility=0.95, presence=0.95)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame_l = np.zeros((240, 320), dtype=np.uint8)
        dummy_stereo = _DummyStereo()

        def _ext_2d(nlm, fw, fh):
            return {j: (fw // 2, fh // 2, 0.95) for j in (0, 1, 2, 4, 8, 12, 16)}

        def _mask_fn(nlm, mw, mh):
            return np.zeros((mh, mw), dtype=np.uint8)

        # Normal CPU (20ms) -> cadence 6
        slot.process_detection(world_lm, lm_mock, None, frame, frame_l, dummy_stereo, "sparse_metric", _ext_2d, _mask_fn, 1.0 / 30.0, 320, 240, False, infer_ms_ema=20.0)
        # Tight CPU (27.5ms) -> cadence stretched >= 18
        slot.process_detection(world_lm, lm_mock, None, frame, frame_l, dummy_stereo, "sparse_metric", _ext_2d, _mask_fn, 1.0 / 30.0, 320, 240, False, infer_ms_ema=27.5)
        # Overloaded CPU (31.5ms) -> SGBM paused (not called)
        slot.process_detection(world_lm, lm_mock, None, frame, frame_l, dummy_stereo, "sparse_metric", _ext_2d, _mask_fn, 1.0 / 30.0, 320, 240, False, infer_ms_ema=31.5)
        self.assertEqual(recorded_cadences, [6, 18], f"Expected SGBM cadences [6, 18] (and paused at 31.5ms), got {recorded_cadences}")

    def test_body_cache_v2_orthogonality_dancer_switch_snapshot_and_full_default(self):
        """Verifies SessionBodyCache v2: Z-orthogonality guard, 10 bones, dancer switch, rotating snapshot, foot tether, and Full AI default."""
        import math
        import tempfile
        from pathlib import Path
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.pose_filters import SkeletonCalibrator
        from sensor.config_manager import DEFAULT_CONFIG

        self.assertEqual(DEFAULT_CONFIG["pose_model"], "full")

        bc = SessionBodyCache()

        def _make_frontal_pose(scale_k: float = 1.0, arm_z_foreshorten: float = 0.0):
            # Upright frontal dancer in Kinect space
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 1.00, 2.00, 0.95)                                  # HipCenter
            j[2] = (0.0, 1.00 + 0.50 * scale_k, 2.00, 0.95)                 # ShoulderCenter (torso=0.50*k)
            j[3] = (0.0, 1.00 + 0.74 * scale_k, 2.00, 0.95)                 # Head (head_neck=0.24*k)
            j[4] = (-0.20 * scale_k, 1.00 + 0.50 * scale_k, 2.00, 0.95)     # ShoulderLeft (sh_w=0.40*k)
            j[8] = (+0.20 * scale_k, 1.00 + 0.50 * scale_k, 2.00, 0.95)     # ShoulderRight
            # Right arm: either clean frontal (dz=0, len=0.30*k) or steeply foreshortened toward camera
            if arm_z_foreshorten > 0.0:
                j[9] = (j[8][0] + 0.05, j[8][1] - 0.05, 2.00 - arm_z_foreshorten, 0.95)
            else:
                j[9] = (j[8][0] + 0.30 * scale_k, j[8][1], 2.00, 0.95)
            j[10] = (j[9][0] + 0.25 * scale_k, j[9][1], j[9][2], 0.95)
            j[11] = (j[10][0] + 0.09 * scale_k, j[10][1], j[10][2], 0.95)
            j[5] = (j[4][0] - 0.30 * scale_k, j[4][1], 2.00, 0.95)
            j[6] = (j[5][0] - 0.25 * scale_k, j[5][1], 2.00, 0.95)
            j[7] = (j[6][0] - 0.09 * scale_k, j[6][1], 2.00, 0.95)
            # Hips & Legs
            j[12] = (-0.12 * scale_k, 1.00, 2.00, 0.95)                     # HipLeft (hip_w=0.24*k)
            j[16] = (+0.12 * scale_k, 1.00, 2.00, 0.95)                     # HipRight
            j[13] = (-0.12 * scale_k, 1.00 - 0.42 * scale_k, 2.00, 0.95)    # KneeLeft (thigh=0.42*k)
            j[17] = (+0.12 * scale_k, 1.00 - 0.42 * scale_k, 2.00, 0.95)    # KneeRight
            j[14] = (-0.12 * scale_k, 1.00 - 0.82 * scale_k, 2.00, 0.95)    # AnkleLeft (calf=0.40*k)
            j[18] = (+0.12 * scale_k, 1.00 - 0.82 * scale_k, 2.00, 0.95)    # AnkleRight
            j[15] = (-0.12 * scale_k, 1.00 - 0.82 * scale_k, 2.00 - 0.14 * scale_k, 0.95)
            j[19] = (+0.12 * scale_k, 1.00 - 0.82 * scale_k, 2.00 - 0.14 * scale_k, 0.95)
            return j

        # 1) Feed 28 clean frontal frames -> O(1) median buffer releases, all 10 bones learned accurately
        clean_p = _make_frontal_pose(1.0)
        for _ in range(28):
            bc.observe(clean_p)
        self.assertEqual(len(bc._bones["upper_arm"].buf), 0, "Median buffer must release after lock (O(1) RAM)")
        self.assertAlmostEqual(bc.get_bone_length("upper_arm"), 0.30, delta=0.01)
        self.assertAlmostEqual(bc.get_hip_width(), 0.24, delta=0.01)
        self.assertAlmostEqual(bc.get_bone_length("head_neck"), 0.24, delta=0.01)
        self.assertIsNotNone(bc.get_composite_height_m())
        self.assertGreaterEqual(bc.get_learning_progress(), 0.85)

        # 2) Steeply foreshortened right arm (pointing at camera, abs(dz) > 0.55*len) must NOT contaminate upper_arm!
        before_ua = bc.get_bone_length("upper_arm")
        foreshortened_p = _make_frontal_pose(1.0, arm_z_foreshorten=0.22)
        for _ in range(15):
            bc.observe(foreshortened_p)
        self.assertAlmostEqual(bc.get_bone_length("upper_arm"), before_ua, delta=0.005)

        # 3) Composite-height continuous scale refinement nudges SkeletonCalibrator toward target_height_m
        calib = SkeletonCalibrator(target_height_m=1.75)
        calib.is_calibrated = True
        calib.scale = 1.00
        self.assertTrue(calib.refine_scale_from_composite_height(1.50))
        self.assertGreater(calib.scale, 1.00)

        # 4) Dynamic learned foot tether in AdaptiveSmoother clamps detached foot to ~1.35 * learned_foot_length
        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        sm.apply(clean_p, dt=1.0 / 30.0)
        far_foot = list(clean_p)
        far_foot[15] = (far_foot[14][0], far_foot[14][1], far_foot[14][2] - 0.50, 0.95)
        out_ft = sm.apply(far_foot, dt=1.0 / 30.0, learned_foot_length=0.12)
        self.assertLessEqual(math.dist(out_ft[14][:3], out_ft[15][:3]), 0.12 * 1.35 + 0.005)

        # 5) Rotating per-session disk snapshot writes & clears cleanly
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            snap_path = bc.save_session_snapshot(slot_index=0, logs_dir=td)
            self.assertIsNotNone(snap_path)
            self.assertTrue(snap_path.exists())
            SessionBodyCache.clear_session_snapshot(logs_dir=td)
            self.assertFalse(snap_path.exists())

        # 6) Automatic 1P dancer-switch detection resets cache after 30 consecutive >22% divergent frontal frames
        smaller_dancer = _make_frontal_pose(0.75)  # 25% smaller torso & shoulders
        switched = False
        for _ in range(32):
            bc.observe(smaller_dancer)
            if bc.last_switch_detected:
                switched = True
                break
        self.assertTrue(switched, "Sustained >22% torso/shoulder shift for 30 frames must auto-reset cache")

    def test_slow_move_c1_smoothness_and_knee_relative_foot_coasting(self):
        """Verifies C1-continuous slow-move smoothness (no stick-slip) and knee-relative ankle/foot coasting on kicks/cha-cha."""
        from types import SimpleNamespace
        import numpy as np
        from skalitz.engine.player_slot import PlayerSlotState

        # 1) Smooth slow hand sweep (0.35 m/s): C1 stillness blend must produce smooth velocity (|dv|/v < 0.35)
        dt = 1.0 / 30.0
        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)
        xs = []
        for k in range(25):
            x = 0.35 * k * dt
            pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            pose[8] = (0.20, 1.45, 2.0, 0.95)
            pose[9] = (0.25 + x * 0.5, 1.25, 2.0, 0.95)
            pose[10] = (0.25 + x, 1.15, 2.0, 0.95)
            pose[11] = (0.32 + x, 1.15, 2.0, 0.95)
            out = sm.apply(pose, dt=dt)
            xs.append(out[11][0])
        vels = [(xs[i] - xs[i - 1]) / dt for i in range(6, len(xs))]
        dvs = [abs(vels[i] - vels[i - 1]) / max(0.15, abs(vels[i])) for i in range(1, len(vels))]
        self.assertLess(max(dvs), 0.35, f"Slow move must be C1-smooth without stick-slip, got max |dv|/v={max(dvs):.2f}")

        # 2) Knee-relative ankle/foot coasting: kicking foot momentarily occluded must NOT teleport straight down to floor
        slot = PlayerSlotState(slot_index=0, cfg={"entry_confirm_frames": 1})
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        norm_lm = [SimpleNamespace(x=0.5, y=0.5, visibility=0.95, presence=0.95) for _ in range(33)]
        norm_lm[11] = SimpleNamespace(x=0.42, y=0.35, visibility=0.95, presence=0.95)
        norm_lm[12] = SimpleNamespace(x=0.58, y=0.35, visibility=0.95, presence=0.95)
        norm_lm[23] = SimpleNamespace(x=0.45, y=0.58, visibility=0.95, presence=0.95)
        norm_lm[24] = SimpleNamespace(x=0.55, y=0.58, visibility=0.95, presence=0.95)
        world_lm = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        world_lm[0] = SimpleNamespace(x=0.0, y=-0.70, z=0.0, visibility=0.95, presence=0.95)
        world_lm[11] = SimpleNamespace(x=-0.18, y=-0.45, z=0.0, visibility=0.95, presence=0.95)
        world_lm[12] = SimpleNamespace(x=0.18, y=-0.45, z=0.0, visibility=0.95, presence=0.95)
        world_lm[23] = SimpleNamespace(x=-0.12, y=0.0, z=0.0, visibility=0.95, presence=0.95)
        world_lm[24] = SimpleNamespace(x=0.12, y=0.0, z=0.0, visibility=0.95, presence=0.95)
        world_lm[25] = SimpleNamespace(x=-0.12, y=0.42, z=0.0, visibility=0.95, presence=0.95)
        world_lm[26] = SimpleNamespace(x=0.20, y=0.30, z=-0.15, visibility=0.95, presence=0.95)   # Raised right knee
        world_lm[27] = SimpleNamespace(x=-0.12, y=0.82, z=0.0, visibility=0.95, presence=0.95)
        world_lm[28] = SimpleNamespace(x=0.45, y=0.35, z=-0.25, visibility=0.95, presence=0.95)   # Kicked right ankle (high/out!)
        world_lm[32] = SimpleNamespace(x=0.52, y=0.35, z=-0.30, visibility=0.95, presence=0.95)   # Kicked right foot

        _ext_2d = lambda nlm, fw, fh: {}
        _mask_fn = lambda nlm, mw, mh: np.zeros((mh, mw), dtype=np.uint8)
        pf1 = slot.process_detection(world_lm, norm_lm, None, frame, None, None, "disabled", _ext_2d, _mask_fn, dt, 320, 240, False)
        self.assertIsNotNone(pf1)
        ank_y_kicking = pf1.kinect_joints[18][1]

        # Now occlude right ankle (vis=0.05) for 1 frame while knee stays visible -> must coast near kicked height, not drop ~40cm!
        norm_occ = list(norm_lm)
        norm_occ[28] = SimpleNamespace(x=0.5, y=0.5, visibility=0.05, presence=0.05)
        pf2 = slot.process_detection(world_lm, norm_occ, None, frame, None, None, "disabled", _ext_2d, _mask_fn, dt, 320, 240, False)
        self.assertIsNotNone(pf2)
        self.assertLess(
            abs(pf2.kinect_joints[18][1] - ank_y_kicking),
            0.12,
            f"Transiently occluded kicking ankle must coast near kicked height instead of teleporting to floor (before={ank_y_kicking:.2f}, after={pf2.kinect_joints[18][1]:.2f})",
        )

    def test_ps4_frame_streamer_lazy_demux_and_bgr(self):
        """PS4FrameStreamer latches raw ISP frames with zero USB-thread conversion and demuxes lazily on read."""
        import numpy as np
        from sensor.ps4_backend.constants import find_isp_geometry
        from sensor.ps4_backend.frame_streamer import PS4CameraBackend

        geom = find_isp_geometry(640, 400, 60)
        streamer = PS4CameraBackend(target_w=640, target_h=400, target_fps=60, eye="right")
        raw1 = np.full(geom.frame_bytes, 128, dtype=np.uint8)
        raw2 = np.full(geom.frame_bytes, 180, dtype=np.uint8)

        # Publishing two consecutive 60 Hz frames must NOT perform demux/BGR yet
        streamer._publish_raw_frame(raw1, geom, pts=100)
        streamer._publish_raw_frame(raw2, geom, pts=200)
        self.assertEqual(streamer._frame_seq, 2)
        self.assertEqual(streamer._demuxed_seq, 0)
        self.assertEqual(streamer._bgr_seq, 0)
        self.assertIsNone(streamer._selected_bgr)

        # First read_frame() lazily demuxes & converts ONLY frame 2
        bgr = streamer.read_frame(only_new=True)
        self.assertIsNotNone(bgr)
        self.assertEqual(bgr.shape, (400, 640, 3))
        self.assertEqual(streamer._demuxed_seq, 2)
        self.assertEqual(streamer._bgr_seq, 2)
        self.assertIsNone(streamer.read_frame(only_new=True))

        # Synchronized secondary mono plane reuses the already-demuxed YUY2 latch
        left_mono = streamer.read_left_mono()
        self.assertIsNotNone(left_mono)
        self.assertEqual(left_mono.shape, (400, 640))

        # Switching eye invalidates BGR cache and converts lazily on next read
        streamer.set_eye("left")
        bgr_l = streamer.read_frame(only_new=False)
        self.assertIsNotNone(bgr_l)
        self.assertEqual(bgr_l.shape, (400, 640, 3))
        self.assertEqual(streamer._bgr_eye, "left")

    def test_coupled_elbow_wrist_forearm_tether_on_circular_wheel(self):
        """Fast circular arm wheels keep forearm rigidly near learned length (no 22->35cm rubber-band)."""
        import math
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        l_fore = 0.265
        max_fore_seen = 0.0
        for k in range(36):
            theta = (2.0 * math.pi * 1.4) * (k * dt)
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[2] = (0.0, 1.50, 2.0, 0.95)
            j[4] = (-0.19, 1.50, 2.0, 0.95)
            j[8] = (0.19, 1.50, 2.0, 0.95)
            # Right elbow traces smaller circle, right wrist traces full wheel 26.5cm beyond elbow
            ex = 0.19 + 0.14 * math.cos(theta)
            ey = 1.22 + 0.12 * math.sin(theta)
            ez = 1.88 - 0.05 * math.sin(theta)
            wx = ex + l_fore * math.cos(theta + 0.35)
            wy = ey + l_fore * math.sin(theta + 0.35)
            wz = ez - 0.04 * math.cos(theta)
            # Re-normalize exact forearm length in input
            dx, dy, dz = wx - ex, wy - ey, wz - ez
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            wx, wy, wz = ex + dx * (l_fore / d), ey + dy * (l_fore / d), ez + dz * (l_fore / d)
            j[9] = (ex, ey, ez, 0.95)
            j[10] = (wx, wy, wz, 0.95)
            j[11] = (wx + (wx - ex) * 0.32, wy + (wy - ey) * 0.32, wz + (wz - ez) * 0.32, 0.95)
            out = sm.apply(j, dt=dt, learned_hand_length=0.09, learned_forearm_length=l_fore)
            if k >= 3:
                f_out = math.dist(out[9][:3], out[10][:3])
                max_fore_seen = max(max_fore_seen, f_out)
        self.assertLess(
            max_fore_seen,
            l_fore * 1.19,
            f"Forearm rubber-banded during fast circular wheel: {max_fore_seen*100:.1f}cm (expected <= {l_fore*119:.1f}cm)",
        )

    def test_conditional_lazy_pyrlk_skips_clean_and_recovers_on_risk(self):
        """WristOpticalFlowTracker skips PyrLK on clean separated wrists and lazily materializes luma on risk."""
        import numpy as np
        import cv2
        from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker

        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x = x
                self.y = y
                self.z = 0.0
                self.visibility = v
                self.presence = v

        def _make_textured_frame(lx, ly, rx, ry):
            # Deterministic rich textured frame so PyrLK has crisp corners around both wrists
            rng = np.random.RandomState(42)
            bg = rng.randint(10, 35, (400, 640, 3), dtype=np.uint8)
            for cx_n, cy_n, col in ((lx, ly, (220, 240, 200)), (rx, ry, (180, 230, 250))):
                cx, cy = int(cx_n * 640), int(cy_n * 400)
                cv2.rectangle(bg, (cx - 18, cy - 18), (cx + 18, cy + 18), col, -1)
                cv2.line(bg, (cx - 16, cy - 16), (cx + 16, cy + 16), (20, 20, 20), 2)
                cv2.line(bg, (cx - 16, cy + 16), (cx + 16, cy - 16), (20, 20, 20), 2)
            return bg

        def _make_lms(lx, ly, rx, ry, cl=0.92, cr=0.92):
            lms = [_LM(0.5, 0.5, 0.95) for _ in range(33)]
            lms[11] = _LM(0.35, 0.30, 0.95)
            lms[12] = _LM(0.65, 0.30, 0.95)
            lms[15] = _LM(lx, ly, cl)
            lms[16] = _LM(rx, ry, cr)
            return lms

        base_j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        base_j[4] = (-0.20, 1.40, 2.0, 0.95)
        base_j[5] = (-0.30, 1.20, 2.0, 0.95)
        base_j[6] = (-0.35, 1.00, 2.0, 0.92)
        base_j[7] = (-0.38, 0.92, 2.0, 0.92)
        base_j[8] = (0.20, 1.40, 2.0, 0.95)
        base_j[9] = (0.30, 1.20, 2.0, 0.95)
        base_j[10] = (0.35, 1.00, 2.0, 0.92)
        base_j[11] = (0.38, 0.92, 2.0, 0.92)

        tracker = WristOpticalFlowTracker()

        # Frame 0 & Frame 1: clean, high-conf, well-separated wrists -> must skip PyrLK completely
        f0 = _make_textured_frame(0.25, 0.50, 0.75, 0.50)
        tracker.refine(f0, _make_lms(0.25, 0.50, 0.75, 0.50), base_j)
        self.assertTrue(tracker.last_flow_skipped)
        self.assertIsNone(tracker._prev_gray)
        self.assertIsNotNone(tracker._prev_luma_snap)

        f1 = _make_textured_frame(0.26, 0.50, 0.74, 0.50)
        tracker.refine(f1, _make_lms(0.26, 0.50, 0.74, 0.50), base_j)
        self.assertTrue(tracker.last_flow_skipped)

        # Frame 2: wrists barely moved in pixels, but MediaPipe abruptly swapped Left <-> Right!
        # Jump > 0.10 must wake PyrLK, lazily materialize luma from f1 snapshot, and un-swap cleanly.
        f2 = _make_textured_frame(0.27, 0.50, 0.73, 0.50)
        swapped_j = list(base_j)
        swapped_j[5], swapped_j[9] = swapped_j[9], swapped_j[5]
        swapped_j[6], swapped_j[10] = swapped_j[10], swapped_j[6]
        swapped_j[7], swapped_j[11] = swapped_j[11], swapped_j[7]
        out2 = tracker.refine(f2, _make_lms(0.73, 0.50, 0.27, 0.50), swapped_j)
        self.assertFalse(tracker.last_flow_skipped)
        self.assertTrue(tracker.last_optical_unswapped, "Lazy PyrLK must still un-swap after skipped frames")
        self.assertAlmostEqual(out2[6][0], base_j[6][0], delta=1e-5)
        self.assertAlmostEqual(out2[10][0], base_j[10][0], delta=1e-5)

        # Frame 3: low-confidence wrist dip must also wake PyrLK
        low_j = list(base_j)
        low_j[6] = (-0.35, 1.00, 2.0, 0.35)
        tracker.refine(f2, _make_lms(0.27, 0.50, 0.73, 0.50, cl=0.35, cr=0.92), low_j)
        self.assertFalse(tracker.last_flow_skipped)

    def test_kinect_image_shm_skip_bgra_preserves_color_and_updates_mask(self):
        """skip_bgra=True skips the 1.23MB color write while updating seqlock, timestamp, and 320x240 mask."""
        import os
        import struct
        import numpy as np
        from sensor.kinect_shared_memory import (
            KinectImageSharedMemory,
            IMAGE_HEADER_FMT,
            IMAGE_HEADER_SIZE,
            IMAGE_BGRA_SIZE,
            MASK_W,
            MASK_H,
        )

        tag = f"Local\\LegacyTestSkipBgra_{os.getpid()}"
        shm = KinectImageSharedMemory(tagname=tag)
        try:
            self.assertTrue(shm.is_connected)
            frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
            frame1[:, :] = (10, 20, 30)  # B=10, G=20, R=30
            mask1 = np.zeros((MASK_H, MASK_W), dtype=np.uint8)
            mask1[0:60, 0:80] = 1

            ok1 = shm.write_image_and_mask(frame1, mask1, tracked=True, tracked_mask=1, is_player_index_mask=True)
            self.assertTrue(ok1)
            seq1_v1 = shm.seq_v1
            seq1_v2 = shm.seq_v2
            self.assertEqual(seq1_v1 % 2, 0)
            self.assertEqual(seq1_v2 % 2, 0)

            # Second write with skip_bgra=True and a completely different color + new P2 mask
            frame2 = np.full((480, 640, 3), 200, dtype=np.uint8)
            mask2 = np.zeros((MASK_H, MASK_W), dtype=np.uint8)
            mask2[180:230, 240:310] = 2

            ok2 = shm.write_image_and_mask(
                frame2, mask2, tracked=True, tracked_mask=2, is_player_index_mask=True, skip_bgra=True
            )
            self.assertTrue(ok2)

            for mm, prev_seq, expected_mask_val in ((shm.mm_v1, seq1_v1, 255), (shm.mm_v2, seq1_v2, 2)):
                mm.seek(0)
                _, _, seq, _, w, h, _ = struct.unpack(IMAGE_HEADER_FMT, mm.read(IMAGE_HEADER_SIZE))
                self.assertGreater(seq, prev_seq)
                self.assertEqual(seq % 2, 0)
                self.assertEqual((w, h), (640, 480))
                # First pixel BGRA must still be (10, 20, 30, 255) from frame1!
                first_px = tuple(mm.read(4))
                self.assertEqual(first_px, (10, 20, 30, 255))
                # Mask must reflect mask2 (old region cleared to 0, new region updated)
                mm.seek(IMAGE_HEADER_SIZE + IMAGE_BGRA_SIZE)
                mask_bytes = np.frombuffer(mm.read(MASK_W * MASK_H), dtype=np.uint8).reshape((MASK_H, MASK_W))
                self.assertEqual(int(mask_bytes[10, 10]), 0)
                self.assertEqual(int(mask_bytes[200, 280]), expected_mask_val)
        finally:
            shm.close()

    def test_shoulder_frame_rotates_entangled_arm_with_torso_yaw(self):
        """Entangled rear arm anchored in local torso/shoulder frame rotates smoothly with torso yaw."""
        import math
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        def _make_pose(yaw_rad=0.0, left_entangled=False):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)   # HipCenter
            j[2] = (0.0, 1.45, 2.0, 0.95)   # ShoulderCenter
            sh_half = 0.20
            cx, cz = math.cos(yaw_rad), math.sin(yaw_rad)
            # Rotate shoulders around Y axis by yaw_rad: u_right = (cx, 0, cz), u_back = (-cz, 0, cx)
            sh_l = (-sh_half * cx, 1.45, 2.0 - sh_half * cz, 0.95)
            sh_r = (sh_half * cx, 1.45, 2.0 + sh_half * cz, 0.95)
            j[4] = sh_l
            j[8] = sh_r
            # Right arm visible in front of body
            j[9] = (sh_r[0] + 0.08 * cx, 1.20, sh_r[2] - 0.12 * cx, 0.95)
            j[10] = (sh_r[0] + 0.14 * cx, 1.05, sh_r[2] - 0.22 * cx, 0.95)
            j[11] = (sh_r[0] + 0.16 * cx, 0.98, sh_r[2] - 0.26 * cx, 0.95)
            if left_entangled:
                # Left arm glued onto right front arm with weak confidence
                j[5] = (j[9][0], j[9][1], j[9][2], 0.30)
                j[6] = (j[10][0], j[10][1], j[10][2], 0.28)
                j[7] = (j[11][0], j[11][1], j[11][2], 0.25)
            else:
                # Left arm cleanly behind left back (+Z = behind)
                j[5] = (sh_l[0] - 0.06, 1.20, sh_l[2] + 0.12, 0.92)
                j[6] = (sh_l[0] - 0.02, 1.02, sh_l[2] + 0.18, 0.92)
                j[7] = (sh_l[0] + 0.02, 0.96, sh_l[2] + 0.20, 0.90)
            return j

        sm = AdaptiveSmoother(base_alpha=0.70, alpha_fast=0.92)
        dt = 1.0 / 30.0
        # Clean frontal frame seeds local behind-back left arm
        sm.apply(_make_pose(0.0, left_entangled=False), dt=dt)
        sm.apply(_make_pose(0.0, left_entangled=False), dt=dt)
        # Left arm entangles onto front arm, then torso rotates 60 degrees over 12 frames
        out_yaw = None
        for k in range(1, 13):
            yaw = math.radians(60.0) * (k / 12.0)
            out_yaw = sm.apply(_make_pose(yaw, left_entangled=True), dt=dt)
        self.assertEqual(sm._entangled_arm, "left")
        # At +60 deg yaw, u_back points toward (-sin(60), 0, cos(60)) = (-0.866, 0, 0.5)
        # so the left wrist must have rotated to the LEFT (-X) of the left shoulder, not stayed at X≈sh_l.x!
        self.assertLess(
            out_yaw[6][0] - out_yaw[4][0],
            -0.08,
            f"Anchored rear arm must rotate with torso yaw (-X behind back), got dx={out_yaw[6][0]-out_yaw[4][0]:.3f}",
        )

    def test_rear_arm_occlusion_anchor_holds_and_releases_cleanly(self):
        """Isolated rear-arm occlusion (far from other arm) anchors to shoulder, resists chest clip, and unlocks in 2 clean frames."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        def _base(wl_pos, wl_conf, el_pos, el_conf, sh_shift_x=0.0):
            j = [(sh_shift_x, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (sh_shift_x, 0.95, 2.0, 0.95)
            j[2] = (sh_shift_x, 1.45, 2.0, 0.95)
            j[4] = (sh_shift_x - 0.20, 1.45, 2.0, 0.95)
            j[8] = (sh_shift_x + 0.20, 1.45, 2.0, 0.95)
            # Right arm wide open to the right (far from left arm -> entanglement must NOT trigger)
            j[9] = (sh_shift_x + 0.45, 1.35, 1.95, 0.95)
            j[10] = (sh_shift_x + 0.68, 1.25, 1.90, 0.95)
            j[11] = (sh_shift_x + 0.76, 1.22, 1.88, 0.95)
            # Left arm
            j[5] = (el_pos[0], el_pos[1], el_pos[2], el_conf)
            j[6] = (wl_pos[0], wl_pos[1], wl_pos[2], wl_conf)
            j[7] = (wl_pos[0] + 0.03, wl_pos[1] - 0.06, wl_pos[2] + 0.02, wl_conf)
            return j

        sm = AdaptiveSmoother(base_alpha=0.70, alpha_fast=0.92)
        dt = 1.0 / 30.0
        # 3 clean frames moving left wrist behind back
        for k in range(3):
            p = _base((-0.14 + 0.02 * k, 1.05, 2.14 + 0.02 * k), 0.92, (-0.24, 1.20, 2.10), 0.92)
            sm.apply(p, dt=dt)

        # Heavy rear occlusion: MediaPipe drops left wrist conf to 0.20 and hallucinates it forward inside chest (Z=1.80)
        # while the dancer steps +0.25m to the right!
        out_occ = None
        for k in range(6):
            shift = 0.04 * (k + 1)
            p_occ = _base((shift - 0.02, 1.15, 1.80), 0.20, (shift - 0.08, 1.25, 1.90), 0.30, sh_shift_x=shift)
            out_occ = sm.apply(p_occ, dt=dt)
        self.assertIn("left", sm._rear_occ_anchor)
        self.assertNotIn("right", sm._rear_occ_anchor)
        # Left wrist must stay BEHIND the spine plane (Z > 2.02) and follow the shoulder's +X translation
        self.assertGreater(out_occ[6][2], 2.02, f"Rear-occluded wrist clipped through chest: z={out_occ[6][2]:.3f}")
        self.assertGreater(out_occ[6][0], 0.02, f"Rear-occluded wrist failed to translate with shoulder: x={out_occ[6][0]:.3f}")
        # Right visible arm stays untouched at wide-open position
        self.assertGreater(out_occ[10][0], 0.85)

        # Reappearance: 2 clean high-conf frames unlock, and within 8 frames (~266 ms) Z returns smoothly to front
        for _ in range(8):
            p_vis = _base((-0.15, 1.35, 1.75), 0.92, (-0.28, 1.28, 1.88), 0.92, sh_shift_x=0.24)
            out_vis = sm.apply(p_vis, dt=dt)
        self.assertNotIn("left", sm._rear_occ_anchor)
        self.assertLess(out_vis[6][2], 1.92, "Reappeared arm must smoothly unlock and return to front Z")

    def test_rear_arm_occlusion_never_triggers_on_visible_arms(self):
        """Visible fast swings and frontal poses (conf >= 0.65) never activate rear-arm occlusion anchor."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother(base_alpha=0.70, alpha_fast=0.92)
        dt = 1.0 / 30.0
        for k in range(12):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = (0.0, 1.45, 2.0, 0.95)
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[5] = (-0.30, 1.25, 1.95, 0.90)
            j[6] = (-0.35 + 0.04 * k, 1.15, 1.88, 0.85)
            j[7] = (-0.38 + 0.04 * k, 1.10, 1.85, 0.82)
            j[9] = (0.30, 1.25, 1.95, 0.90)
            j[10] = (0.35 - 0.03 * k, 1.20, 1.90, 0.88)
            j[11] = (0.38 - 0.03 * k, 1.16, 1.87, 0.85)
            sm.apply(j, dt=dt)
            self.assertEqual(len(sm._rear_occ_anchor), 0)

    def test_stereo_adaptive_wrist_patch_and_lr_consistency(self):
        """Adaptive 19x19 fallback recovers smooth-center wrists, while L<->R consistency rejects false background locks."""
        import numpy as np
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        h, w = 400, 640
        rng = np.random.RandomState(7)
        right = np.full((h, w, 3), 120, dtype=np.uint8)
        left = np.full((h, w, 3), 120, dtype=np.uint8)

        # Wrist 6 at (300, 200) in right eye: flat 13x13 center (std=0), rich border at radius 7..9 px
        # Shifted by exact disparity d=20 px in left eye (320, 200)
        border_tex = rng.randint(20, 240, (21, 21), dtype=np.uint8)
        border_tex[4:17, 4:17] = 128  # 13x13 center is completely flat (std=0.0)
        for ch in range(3):
            right[190:211, 290:311, ch] = border_tex
            left[190:211, 310:331, ch] = border_tex

        # Wrist 10 at (180, 200) in right eye: weak noisy copy of a patch that actually belongs to u_r=165!
        # Left eye has the clean patch at u_l=205 (so forward match from 180 lands on 205,
        # but reverse match from 205 in left eye locks onto the exact copy at 165 in right eye -> |165-180|=15 > 2px!)
        pat = rng.randint(30, 230, (13, 13), dtype=np.uint8)
        weak_pat = (pat.astype(np.float32) * 0.7 + rng.randint(0, 50, (13, 13))).clip(0, 255).astype(np.uint8)
        for ch in range(3):
            right[194:207, 174:187, ch] = weak_pat
            right[194:207, 159:172, ch] = pat
            left[194:207, 199:212, ch] = pat

        eng = StereoDepthEngine()
        res = eng.triangulate_sparse_joints(
            left, right, {6: (300.0, 200.0, 0.92), 10: (180.0, 200.0, 0.92)}, primary_eye="right"
        )
        self.assertIn(6, res, "Adaptive 19x19 wrist patch must recover smooth-center wrist with textured border")
        expected_z = (eng.calibrator.fx * eng.baseline_m) / 20.0
        self.assertAlmostEqual(res[6][2], expected_z, delta=0.12)
        self.assertNotIn(10, res, "Bidirectional L<->R check must reject ambiguous false background lock")

    def test_stereo_limb_z_bias_persists_across_plain_shirt_and_express_ticks(self):
        """Continuous Stereo->Mono Z bias activates across alternating full/express ticks and survives plain-shirt misses."""
        from skalitz.kinematics.pose_filters import SkeletonCalibrator

        cal = SkeletonCalibrator(target_height_m=1.75)
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[0] = (0.0, 0.0, 0.0, 0.95)     # HipCenter
        joints[2] = (0.0, -0.50, 0.0, 0.95)   # ShoulderCenter
        joints[3] = (0.0, -0.75, 0.0, 0.95)   # Head
        joints[4] = (-0.20, -0.45, 0.0, 0.95)
        joints[6] = (-0.25, -0.35, -0.06, 0.92)  # MediaPipe underestimates frontal jab Z (-6 cm)
        joints[8] = (0.20, -0.45, 0.0, 0.95)
        joints[14] = (-0.10, 0.85, 0.0, 0.95)
        joints[18] = (0.10, 0.85, 0.0, 0.95)
        cal.calibrate(joints, legs_visible=True, hips_visible=True)

        # Alternate full-torso stereo ticks and express wrist-only ticks (true wrist is 26 cm forward of torso!)
        full_stereo = {
            0: (0.0, 0.0, 2.00, 0.85),
            2: (0.0, 0.5, 2.00, 0.85),
            6: (-0.25, 0.35, 1.74, 0.85),
        }
        express_wrist = {6: (-0.25, 0.35, 1.74, 0.85)}
        for k in range(10):
            cal.transform(joints, stereo_depths=(full_stereo if k % 2 == 0 else express_wrist))

        self.assertGreaterEqual(cal._stereo_limb_streak[6], 8, "Express wrist ticks must never deadlock streak")
        bias_before_miss = cal._stereo_limb_corr[6]
        self.assertLess(bias_before_miss, -0.04, f"Stereo limb bias must pull frontal jab forward, got {bias_before_miss:.4f}")

        # 6 consecutive plain-shirt frames with stereo_depths=None must retain >= 75% of learned Stereo->Mono bias
        for _ in range(6):
            cal.transform(joints, stereo_depths=None)
        self.assertGreaterEqual(
            abs(cal._stereo_limb_corr[6]),
            abs(bias_before_miss) * 0.75,
            f"Stereo->Mono bias decayed too fast across plain shirt: {cal._stereo_limb_corr[6]:.4f} vs {bias_before_miss:.4f}",
        )

    def test_express_wrist_stereo_runs_on_cadenced_load_ticks(self):
        """Under load (infer_ms_ema > 26ms), odd stereo ticks still triangulate wrists {6, 10} while skipping torso/SGBM."""
        import numpy as np
        from skalitz.engine.player_slot import PlayerSlotState

        class _LM:
            def __init__(self, x, y, z=0.0, v=0.95):
                self.x, self.y, self.z, self.visibility, self.presence = x, y, z, v, v

        class _MockCal:
            def rectify(self, l, r):
                return l, r

        class _MockStereo:
            def __init__(self):
                self.calibrator = _MockCal()
                self.calls = []
                self.sgbm_calls = 0

            def triangulate_sparse_joints(self, rl, rr, joints_2d, primary_eye="right"):
                self.calls.append(set(joints_2d.keys()))
                return {j: (0.0, 0.0, 2.0, 0.85) for j in joints_2d}

            def compute_confirmed_background_mask_cached(self, *args, **kwargs):
                self.sgbm_calls += 1
                return None

        slot = PlayerSlotState(slot_index=0, cfg={"stereo_depth_gate_enabled": True})
        slot.calibrator.stereo_baseline_z = 2.0
        slot._stereo_tick = 0  # Next tick will be 1 (odd -> skip_stereo_this_frame=True under load)

        norm_lm = [_LM(0.5, 0.5) for _ in range(33)]
        world_lm = [_LM(0.0, 0.0, 0.0) for _ in range(33)]
        world_lm[0] = _LM(0.0, -0.75, 0.0)
        world_lm[11], world_lm[12] = _LM(-0.2, -0.45, 0.0), _LM(0.2, -0.45, 0.0)
        world_lm[23], world_lm[24] = _LM(-0.1, 0.0, 0.0), _LM(0.1, 0.0, 0.0)
        world_lm[27], world_lm[28] = _LM(-0.1, 0.85, 0.0), _LM(0.1, 0.85, 0.0)

        frame_bgr = np.zeros((400, 640, 3), dtype=np.uint8)
        frame_left = np.zeros((400, 640), dtype=np.uint8)
        mock_stereo = _MockStereo()

        def _extract_2d(_lm, _w, _h):
            return {j: (320.0, 200.0, 0.95) for j in (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18)}

        def _build_mask(*args, **kwargs):
            return np.zeros((240, 320), dtype=np.uint8)

        slot.process_detection(
            world_lm,
            norm_lm,
            None,
            frame_bgr,
            frame_left,
            mock_stereo,
            "sparse_metric",
            _extract_2d,
            _build_mask,
            1.0 / 30.0,
            640,
            400,
            infer_ms_ema=28.0,
        )
        self.assertEqual(len(mock_stereo.calls), 1)
        self.assertEqual(mock_stereo.calls[0], {6, 10}, f"Odd load tick must triangulate only wrists {{6, 10}}, got {mock_stereo.calls[0]}")
        self.assertEqual(mock_stereo.sgbm_calls, 0, "Odd load tick must skip SGBM background mask")

    def test_thumbs_swim_frontal_cross_body_arms_never_freeze(self):
        """Frontal cross-body digging/swimming (Thumbs swim_l/swim_r) must NEVER be frozen by _guard_arm_entanglement."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        # Sweep both arms in front of the chest across to the left (exact Thumbs swim_l geometry:
        # right elbow crosses midline 15cm in front of torso, parallel to left forearm, conf ~0.62..0.85)
        for k in range(12):
            t = k / 11.0
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = (0.0, 1.45, 2.0, 0.95)
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            # Left arm reaching left-front
            j[5] = (-0.24 - 0.04 * t, 1.24, 1.84, 0.78)
            j[6] = (-0.42 - 0.06 * t, 1.18, 1.72, 0.75)
            j[7] = (-0.50 - 0.06 * t, 1.16, 1.68, 0.72)
            # Right arm crossing midline in front of chest (e_r.x -> -0.03, closer to sh_l than sh_r, 15cm in front!)
            j[9] = (0.12 - 0.16 * t, 1.26, 1.85, 0.62)
            j[10] = (0.02 - 0.36 * t, 1.20, 1.73, 0.62)
            j[11] = (-0.04 - 0.40 * t, 1.18, 1.70, 0.60)
            out = sm.apply(j, dt=dt)
            self.assertIsNone(
                sm._entangled_arm,
                f"Frontal cross-body Thumbs swim falsely triggered entanglement at frame {k}!",
            )
        # Right hand must actually reach across to the left (not stay frozen near right shoulder)
        self.assertLess(out[11][0], -0.35, f"Right hand failed to complete frontal cross-body swim: x={out[11][0]:.3f}")

    def test_arm_crossover_depth_layers_prevents_fusion_during_digging(self):
        """During frontal digging/churning overlap, Front Layer stays free and Back Layer coasts in its own Z layer."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        def _make_dig(lx, ly, lz, rx, ry, rz, lconf=0.85, rconf=0.92):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = (0.0, 1.45, 2.0, 0.95)
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[5] = (lx - 0.12, ly + 0.14, lz + 0.06, lconf)
            j[6] = (lx, ly, lz, lconf)
            j[7] = (lx + 0.04, ly - 0.05, lz - 0.02, lconf)
            j[9] = (rx + 0.12, ry + 0.14, rz + 0.06, rconf)
            j[10] = (rx, ry, rz, rconf)
            j[11] = (rx - 0.04, ry - 0.05, rz - 0.02, rconf)
            return j

        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        # Frames 0..3: separated hands approaching each other in opposite directions (digging/rolling)
        # Right hand (Front Layer, Z=1.66) moving right+down; Left hand (Back Layer, Z=1.84) moving left+up
        for k in range(4):
            p = _make_dig(
                lx=0.20 - 0.04 * k, ly=1.06 + 0.025 * k, lz=1.84,
                rx=-0.20 + 0.04 * k, ry=1.18 - 0.025 * k, rz=1.66,
            )
            sm.apply(p, dt=dt)
        self.assertIsNone(sm._layer_back_side)

        # Frames 4..5: hands overlap in camera XY; MediaPipe fuses Back Layer (Left) right onto Front Layer (Right)!
        out_ov = None
        for k in range(2):
            rx_f = -0.02 + 0.05 * k
            ry_f = 1.08 - 0.025 * k
            # Left wrist fused onto Right wrist at (rx_f, ry_f, 1.67) with weaker conf
            p_fused = _make_dig(
                lx=rx_f + 0.01, ly=ry_f + 0.01, lz=1.67,
                rx=rx_f, ry=ry_f, rz=1.66,
                lconf=0.58, rconf=0.92,
            )
            out_ov = sm.apply(p_fused, dt=dt)

        self.assertEqual(sm._layer_back_side, "left", "Deeper left arm must be classified as Back Layer")
        # Back Layer (left wrist) must keep Z separation from Front Layer without hijacking/teleporting XY
        self.assertGreater(
            out_ov[6][2],
            out_ov[10][2] + 0.04,
            f"Back Layer wrist lost Z separation from Front Layer: left_z={out_ov[6][2]:.3f} vs right_z={out_ov[10][2]:.3f}",
        )

        # Frames 6..8: wrists cleanly separate again -> Back Layer unlocks cleanly
        for k in range(3):
            p_sep = _make_dig(
                lx=-0.22 - 0.03 * k, ly=1.22, lz=1.82,
                rx=0.22 + 0.03 * k, ry=1.02, rz=1.68,
            )
            sm.apply(p_sep, dt=dt)
        self.assertIsNone(sm._layer_back_side, "Back Layer must release cleanly once wrists separate")

    def test_arm_crossover_depth_layers_ignores_static_claps(self):
        """Static/slow symmetric claps in front of chest do not trigger crossover layer coasting."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        for k in range(8):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = (0.0, 1.45, 2.0, 0.95)
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            gap = 0.16 if k < 4 else 0.04
            j[5] = (-0.24, 1.22, 1.85, 0.90)
            j[6] = (-gap * 0.5, 1.18, 1.74, 0.92)
            j[7] = (-gap * 0.3, 1.22, 1.72, 0.92)
            j[9] = (0.24, 1.22, 1.85, 0.90)
            j[10] = (gap * 0.5, 1.18, 1.74, 0.92)
            j[11] = (gap * 0.3, 1.22, 1.72, 0.92)
            sm.apply(j, dt=dt)
        self.assertIsNone(sm._layer_back_side)

    def test_stationary_xy_monocular_z_flip_is_clamped_without_hurting_jabs(self):
        """Stationary-XY +55cm monocular Z-inversion (Thumbs verseclicend/swim_end) is damped cleanly."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 25.0  # 25 FPS worst-case (40ms)
        # Hold hand above head at Z=1.56 (-44cm in front of shoulder)
        for _ in range(4):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[9] = (0.28, 1.68, 1.80, 0.92)
            j[10] = (0.20, 1.92, 1.62, 0.92)
            j[11] = (0.14, 1.96, 1.56, 0.92)
            out_prev = sm.apply(j, dt=dt)

        # Simulate 3-frame MediaPipe monocular Z sign flip (+18cm/frame backward while XY is stationary!)
        max_step_z = 0.0
        for k in range(1, 4):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[9] = (0.28, 1.68, 1.80 + 0.06 * k, 0.92)
            j[10] = (0.20, 1.92, 1.62 + 0.17 * k, 0.92)
            j[11] = (0.14, 1.96, 1.56 + 0.18 * k, 0.92)
            out_cur = sm.apply(j, dt=dt)
            max_step_z = max(max_step_z, abs(out_cur[11][2] - out_prev[11][2]))
            out_prev = out_cur

        # Single-frame Z step must be tightly capped (<= 7.5 cm vs 18.6 cm raw explosion!)
        self.assertLess(max_step_z, 0.075, f"Stationary-XY Z-flip escaped clamp: max_step_z={max_step_z*100:.1f}cm")

    def test_apose_auto_lock_locks_bones_and_appearance_within_1s(self):
        """Holding a clean frontal A-Pose for ~0.9s locks all core bones (100%) and Skin vs Shirt HSV signature."""
        import numpy as np
        import cv2
        from skalitz.kinematics.body_cache import SessionBodyCache

        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x, self.y, self.z, self.visibility, self.presence = x, y, 0.0, v, v

        # Synthetic 320x240 BGR frame: dark blue shirt in center + warm skin-tone hands at left/right sides
        frame = np.full((240, 320, 3), (40, 40, 40), dtype=np.uint8)
        cv2.rectangle(frame, (120, 60), (200, 155), (165, 55, 25), -1)   # Blue shirt (BGR)
        cv2.circle(frame, (70, 130), 14, (135, 175, 225), -1)           # Left hand (warm skin BGR)
        cv2.circle(frame, (250, 130), 14, (135, 175, 225), -1)          # Right hand (warm skin BGR)

        lms = [_LM(0.5, 0.5) for _ in range(33)]
        lms[0] = _LM(0.50, 0.20)
        lms[11], lms[12] = _LM(0.42, 0.30), _LM(0.58, 0.30)
        lms[13], lms[14] = _LM(0.32, 0.42), _LM(0.68, 0.42)
        lms[15], lms[16] = _LM(0.22, 0.54), _LM(0.78, 0.54)
        lms[19], lms[20] = _LM(0.21, 0.55), _LM(0.79, 0.55)
        lms[23], lms[24] = _LM(0.44, 0.58), _LM(0.56, 0.58)
        lms[25], lms[26] = _LM(0.44, 0.76), _LM(0.56, 0.76)
        lms[27], lms[28] = _LM(0.44, 0.92), _LM(0.56, 0.92)
        lms[31], lms[32] = _LM(0.43, 0.95), _LM(0.57, 0.95)

        j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        j[0] = (0.0, 0.95, 2.0, 0.95)
        j[2] = (0.0, 1.45, 2.0, 0.95)
        j[3] = (0.0, 1.68, 2.0, 0.95)
        j[4] = (-0.20, 1.45, 2.0, 0.95)
        j[5] = (-0.36, 1.22, 2.0, 0.95)
        j[6] = (-0.50, 1.02, 2.0, 0.95)
        j[7] = (-0.55, 0.95, 2.0, 0.95)
        j[8] = (0.20, 1.45, 2.0, 0.95)
        j[9] = (0.36, 1.22, 2.0, 0.95)
        j[10] = (0.50, 1.02, 2.0, 0.95)
        j[11] = (0.55, 0.95, 2.0, 0.95)
        j[12], j[16] = (-0.13, 0.95, 2.0, 0.95), (0.13, 0.95, 2.0, 0.95)
        j[13], j[17] = (-0.13, 0.50, 2.0, 0.95), (0.13, 0.50, 2.0, 0.95)
        j[14], j[18] = (-0.13, 0.08, 2.0, 0.95), (0.13, 0.08, 2.0, 0.95)
        j[15], j[19] = (-0.13, 0.02, 1.90, 0.95), (0.13, 0.02, 1.90, 0.95)

        cache = SessionBodyCache()
        dt = 1.0 / 30.0
        for _ in range(28):
            cache.observe(j, lms)
            cache.observe_a_pose(j, lms, frame_bgr=frame, dt=dt)

        self.assertTrue(cache.a_pose_locked, "0.93s clean A-Pose must engage A-Pose Auto-Lock")
        self.assertTrue(cache.appearance.skin_shirt_ready, "Contrasting skin vs blue shirt must activate Skin/Shirt signature")
        summ = cache.get_summary()
        self.assertTrue(summ["a_pose_locked"])
        self.assertTrue(summ["skin_shirt_ready"])
        self.assertEqual(summ["learning_pct"], 100)

    def test_appearance_signature_detects_shirt_slip_and_finds_hand_centroid(self):
        """BodyAppearanceSignature flags wrist slipped onto shirt pixels and recovers nearby skin hand centroid."""
        import numpy as np
        import cv2
        from skalitz.kinematics.body_cache import BodyAppearanceSignature

        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x, self.y, self.z, self.visibility, self.presence = x, y, 0.0, v, v

        # Capture phase: dark blue shirt center + warm skin hands outside torso
        f_cap = np.full((240, 320, 3), (30, 30, 30), dtype=np.uint8)
        cv2.rectangle(f_cap, (115, 55), (205, 165), (170, 50, 20), -1)  # Blue shirt
        cv2.circle(f_cap, (65, 130), 14, (130, 175, 230), -1)          # Skin left
        cv2.circle(f_cap, (255, 130), 14, (130, 175, 230), -1)         # Skin right

        lms = [_LM(0.5, 0.5) for _ in range(33)]
        lms[11], lms[12] = _LM(0.40, 0.28), _LM(0.60, 0.28)
        lms[15], lms[16] = _LM(0.20, 0.54), _LM(0.80, 0.54)
        lms[19], lms[20] = _LM(0.20, 0.54), _LM(0.80, 0.54)
        lms[23], lms[24] = _LM(0.42, 0.62), _LM(0.58, 0.62)

        sig = BodyAppearanceSignature()
        for _ in range(5):
            sig.capture_from_frame(f_cap, lms)
        self.assertTrue(sig.skin_shirt_ready)

        # Query phase: hand is in front of the blue shirt at pixel (168, 110),
        # while MediaPipe wrist slipped 12px left onto pure blue shirt at (156, 110)!
        f_q = np.full((240, 320, 3), (30, 30, 30), dtype=np.uint8)
        cv2.rectangle(f_q, (115, 55), (205, 165), (170, 50, 20), -1)
        cv2.circle(f_q, (168, 110), 7, (130, 175, 230), -1)  # Real skin hand

        d_hand, d_shirt = sig.score_wrist_patch(f_q, 152.0 / 320.0, 110.0 / 240.0)
        self.assertLess(d_shirt, 0.35, f"Shirt patch must match shirt_hist closely, got {d_shirt:.3f}")
        self.assertGreater(d_hand, 0.58, f"Shirt patch must diverge from hand_hist, got {d_hand:.3f}")

        centroid = sig.find_local_hand_centroid(f_q, 156.0 / 320.0, 110.0 / 240.0, radius_px=20)
        self.assertIsNotNone(centroid, "Must locate nearby real skin hand centroid")
        self.assertAlmostEqual(centroid[0] * 320.0, 168.0, delta=4.0)
        self.assertAlmostEqual(centroid[1] * 240.0, 110.0, delta=4.0)

    def test_apose_lock_never_triggers_during_active_dancing(self):
        """Fast moving arms during dancing never falsely engage A-Pose Auto-Lock."""
        from skalitz.kinematics.body_cache import SessionBodyCache

        cache = SessionBodyCache()
        dt = 1.0 / 30.0
        for k in range(35):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = (0.0, 1.45, 2.0, 0.95)
            j[4], j[8] = (-0.20, 1.45, 2.0, 0.95), (0.20, 1.45, 2.0, 0.95)
            j[5], j[9] = (-0.34, 1.24, 2.0, 0.95), (0.34, 1.24, 2.0, 0.95)
            # Wrists oscillating quickly (> 6cm/frame)
            osc = 0.08 * (1 if k % 2 == 0 else -1)
            j[6] = (-0.48, 1.08 + osc, 2.0, 0.95)
            j[10] = (0.48, 1.08 - osc, 2.0, 0.95)
            j[12], j[16] = (-0.13, 0.95, 2.0, 0.95), (0.13, 0.95, 2.0, 0.95)
            cache.observe(j)
            cache.observe_a_pose(j, dt=dt)
        self.assertFalse(cache.a_pose_locked)

    def test_appearance_continuous_revalidation_adapts_lighting_and_rejects_glitches(self):
        """Post-A-Pose appearance revalidation gently adapts to lighting shifts while rejecting sudden glitches."""
        import numpy as np
        import cv2
        from skalitz.kinematics.body_cache import BodyAppearanceSignature

        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x, self.y, self.z, self.visibility, self.presence = x, y, 0.0, v, v

        def _make_frame(shirt_bgr, hand_bgr):
            f = np.full((240, 320, 3), (30, 30, 30), dtype=np.uint8)
            cv2.rectangle(f, (115, 55), (205, 165), shirt_bgr, -1)
            cv2.circle(f, (65, 130), 14, hand_bgr, -1)
            cv2.circle(f, (255, 130), 14, hand_bgr, -1)
            return f

        lms = [_LM(0.5, 0.5) for _ in range(33)]
        lms[11], lms[12] = _LM(0.40, 0.28), _LM(0.60, 0.28)
        lms[15], lms[16] = _LM(0.20, 0.54), _LM(0.80, 0.54)
        lms[19], lms[20] = _LM(0.20, 0.54), _LM(0.80, 0.54)
        lms[23], lms[24] = _LM(0.42, 0.62), _LM(0.58, 0.62)

        sig = BodyAppearanceSignature()
        f_orig = _make_frame((170, 50, 20), (130, 175, 230))
        for k in range(5):
            sig.capture_from_frame(f_orig, lms, lock_after=(k == 4))
        self.assertTrue(sig.locked)
        self.assertEqual(sig.revalidations, 0)

        # Sudden total glitch (bright green shirt) must be rejected by coherence gate
        f_glitch = _make_frame((20, 220, 20), (130, 175, 230))
        self.assertFalse(sig.capture_from_frame(f_glitch, lms, lock_after=False))
        self.assertEqual(sig.revalidations, 0)

        # Gentle TV lighting shift (slightly dimmer blue shirt + warmer skin) must be accepted
        f_dim = _make_frame((145, 45, 20), (120, 165, 215))
        self.assertTrue(sig.capture_from_frame(f_dim, lms, lock_after=False))
        self.assertEqual(sig.revalidations, 1)

    def test_cross_chest_z_belly_guard_and_post_tether_energy_ceiling(self):
        """Fast horizontal X-crosses clamp spurious Z-belly jumps and post-tether never leaks >8.5 m/s or >180 m/s^2."""
        import math

        dt = 1.0 / 30.0
        smoother = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)

        def _make_pose(hx, hy, hz, wx=None, wy=None, wz=None):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[9] = (0.18, 1.18, 1.92, 0.95)
            j[10] = (wx if wx is not None else hx * 0.85, wy if wy is not None else hy, wz if wz is not None else hz + 0.04, 0.95)
            j[11] = (hx, hy, hz, 0.95)
            return j

        # Warm up on right side
        prev_out = smoother.apply(_make_pose(0.45, 1.15, 1.85), dt=dt, learned_forearm_length=0.27, learned_hand_length=0.09)
        prev_v = (0.0, 0.0, 0.0)

        # Simulate a fast horizontal cross-chest X-sweep with a sudden -14cm monocular Z-belly snap & whip reversal
        sweep = [
            (0.28, 1.15, 1.78),
            (0.05, 1.15, 1.64),   # -14cm Z belly snap during horizontal cross!
            (-0.22, 1.15, 1.62),
            (0.25, 1.15, 1.80),   # violent whip reversal that could trigger post-tether spike
        ]
        max_dz_step = 0.0
        max_spd = 0.0
        max_acc_xy = 0.0
        max_acc_z = 0.0
        for hx, hy, hz in sweep:
            out = smoother.apply(_make_pose(hx, hy, hz), dt=dt, learned_forearm_length=0.27, learned_hand_length=0.09)
            vx = (out[11][0] - prev_out[11][0]) / dt
            vy = (out[11][1] - prev_out[11][1]) / dt
            vz = (out[11][2] - prev_out[11][2]) / dt
            max_dz_step = max(max_dz_step, abs(out[11][2] - prev_out[11][2]))
            max_spd = max(max_spd, math.sqrt(vx * vx + vy * vy + vz * vz))
            max_acc_xy = max(max_acc_xy, math.hypot((vx - prev_v[0]) / dt, (vy - prev_v[1]) / dt))
            max_acc_z = max(max_acc_z, abs((vz - prev_v[2]) / dt))
            prev_v = (vx, vy, vz)
            prev_out = out

        self.assertLess(max_dz_step, 0.075, f"Cross-chest Z-belly step should be damped <7.5cm, got {max_dz_step*100:.1f}cm")
        self.assertLessEqual(max_spd, 8.45, f"Post-tether hand speed must stay <=8.45 m/s, got {max_spd:.2f}")
        self.assertLessEqual(max_acc_xy, 180.0, f"Post-tether XY accel must stay <=180 m/s^2, got {max_acc_xy:.1f}")
        self.assertLessEqual(max_acc_z, 70.0, f"Post-tether Z accel must stay <=70 m/s^2, got {max_acc_z:.1f}")

    def test_capture_ts_dt_and_gold_move_ascent_and_apose_forearm_tether(self):
        """Real capture_ts prevents 60Hz/34Hz aliasing, Gold Move ascent stays crisp, and A-Pose forearm tether resists collapse."""
        import math
        from skalitz.kinematics.pose_filters import CameraSpaceYTracker
        from skalitz.engine.tracker import PoseTracker

        # 1) _next_monotonic_timestamp uses real capture_ts deltas (16.7ms / 33.3ms) instead of inference wall-clock
        dummy = object.__new__(PoseTracker)
        dummy.frame_index = 0
        dummy.last_timestamp_ms = 0
        dummy.last_infer_perf = None
        dummy._last_capture_ts = None
        dummy._start_perf = 0.0
        _, dt0, _ = PoseTracker._next_monotonic_timestamp(dummy, capture_ts=10.000)
        _, dt1, _ = PoseTracker._next_monotonic_timestamp(dummy, capture_ts=10.0167)
        _, dt2, _ = PoseTracker._next_monotonic_timestamp(dummy, capture_ts=10.0500)
        self.assertIsNone(dt0)
        self.assertAlmostEqual(dt1, 0.0167, delta=1e-4)
        self.assertAlmostEqual(dt2, 0.0333, delta=1e-4)

        # 2) A-Pose locked forearm tether resists collapse (19cm) and over-stretch (34cm) + vertical Z-balloon guard
        dt = 1.0 / 30.0
        smoother = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        base_j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        base_j[4], base_j[8] = (-0.20, 1.45, 2.0, 0.95), (0.20, 1.45, 2.0, 0.95)
        base_j[9] = (0.20, 1.18, 1.92, 0.95)
        base_j[10] = (0.20, 0.91, 1.92, 0.95)  # 27cm forearm
        base_j[11] = (0.20, 0.82, 1.92, 0.95)
        smoother.apply(base_j, dt=dt, learned_forearm_length=0.27, learned_hand_length=0.09, a_pose_locked=True)

        # Sudden collapsed forearm (17cm) during X-cross must be pulled back up >= 22cm
        collapsed = list(base_j)
        collapsed[9] = (0.05, 1.18, 1.85, 0.95)
        collapsed[10] = (0.05, 1.01, 1.85, 0.95)  # 17cm raw
        collapsed[11] = (0.05, 0.93, 1.85, 0.95)
        out_c = smoother.apply(collapsed, dt=dt, learned_forearm_length=0.27, learned_hand_length=0.09, a_pose_locked=True)
        fa_c = math.dist(out_c[9][:3], out_c[10][:3])
        self.assertGreaterEqual(fa_c, 0.22, f"A-Pose locked forearm should resist collapse to 17cm, got {fa_c*100:.1f}cm")

        # 3) CameraSpaceYTracker rises promptly from deep squat (-0.50m)
        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x, self.y, self.visibility = x, y, v

        def _norm(sh_y, hip_y):
            l = [_LM(0.5, 0.5) for _ in range(33)]
            l[11], l[12] = _LM(0.58, sh_y), _LM(0.42, sh_y)
            l[23], l[24] = _LM(0.56, hip_y), _LM(0.44, hip_y)
            return l

        yt = CameraSpaceYTracker()
        for _ in range(5):
            yt.update(_norm(0.25, 0.45), dt=dt)
        for _ in range(18):
            yt.update(_norm(0.47, 0.67), dt=dt)  # deep squat ~ -0.55m
        self.assertLess(yt.offset, -0.35)
        # Rise back to standing in 10 frames (~0.33s): must recover > 85% of height
        for _ in range(10):
            yt.update(_norm(0.25, 0.45), dt=dt)
        self.assertGreater(yt.offset, -0.08, f"Squat-to-stand Gold Move ascent lagged: offset={yt.offset:.3f}m")

    def test_light_move_bidirectional_z_gate_blocks_1frame_snap_and_keeps_jab(self):
        """Light XY moves block unconfirmed 1-frame +/-Z snaps (preventing insta-X MALUS) while multi-frame jabs pass."""
        dt = 1.0 / 30.0
        smoother = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)

        def _pose(hx, hy, hz):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[4], j[8] = (-0.20, 1.45, 2.0, 0.95), (0.20, 1.45, 2.0, 0.95)
            j[9] = (0.22, 1.18, 1.92, 0.95)
            j[10] = (hx * 0.9, hy + 0.04, hz + 0.04, 0.95)
            j[11] = (hx, hy, hz, 0.95)
            return j

        p0 = smoother.apply(_pose(0.35, 1.05, 1.85), dt=dt)
        # 1-frame sudden -14cm forward Z snap while XY barely moved (1cm) -> must be strongly damped
        p1 = smoother.apply(_pose(0.36, 1.05, 1.71), dt=dt)
        dz1 = abs(p1[11][2] - p0[11][2])
        self.assertLess(dz1, 0.045, f"Unconfirmed 1-frame -14cm Z snap on light XY move must be <4.5cm, got {dz1*100:.1f}cm")

        # Sustained genuine frontal jab (4 coherent frames forward) -> must unlock and travel forward cleanly
        cur_z = 1.85
        smoother_jab = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        j0 = smoother_jab.apply(_pose(0.35, 1.05, cur_z), dt=dt)
        last_j = j0
        for _step in range(1, 5):
            cur_z -= 0.08
            last_j = smoother_jab.apply(_pose(0.35, 1.05, cur_z), dt=dt)
        total_jab = j0[11][2] - last_j[11][2]
        self.assertGreater(total_jab, 0.16, f"Sustained frontal jab must unlock cleanly, moved only {total_jab*100:.1f}cm")

    def test_durango_body25_ipc_and_quaternion_extraction(self):
        """JDB2 25-joint shared memory (1,680B) and build_durango_body25 produce valid 25 joints + unit quaternions."""
        import math
        import struct
        from sensor.kinect_shared_memory import (
            KinectBody25SharedMemory,
            BODY25_MAGIC,
            BODY25_SHARED_SIZE,
            BODY25_HEADER_FMT,
            expand_joints20_to_body25,
        )
        from skalitz.engine.player_slot import build_durango_body25

        class _LM:
            def __init__(self, x, y, z, v=0.95):
                self.x, self.y, self.z, self.visibility = x, y, z, v

        # Build plausible standing 33-landmark MediaPipe world pose
        world_lms = [_LM(0.0, 0.0, 0.0, 0.95) for _ in range(33)]
        world_lms[15] = _LM(0.22, 0.10, -0.05, 0.96)   # Left wrist
        world_lms[17] = _LM(0.24, 0.15, -0.06, 0.95)   # Left pinky
        world_lms[19] = _LM(0.26, 0.16, -0.07, 0.95)   # Left index
        world_lms[21] = _LM(0.25, 0.12, -0.08, 0.94)   # Left thumb
        world_lms[16] = _LM(-0.22, 0.10, -0.05, 0.96)  # Right wrist
        world_lms[18] = _LM(-0.24, 0.15, -0.06, 0.95)  # Right pinky
        world_lms[20] = _LM(-0.26, 0.16, -0.07, 0.95)  # Right index
        world_lms[22] = _LM(-0.25, 0.12, -0.08, 0.94)  # Right thumb

        joints20 = [(0.0, 0.90, 2.00, 0.95) for _ in range(20)]
        joints20[0] = (0.00, 0.90, 2.00, 0.98)  # HipCenter
        joints20[1] = (0.00, 1.15, 2.00, 0.98)  # Spine
        joints20[2] = (0.00, 1.42, 2.00, 0.98)  # ShoulderCenter
        joints20[3] = (0.00, 1.65, 2.00, 0.98)  # Head
        joints20[6] = (-0.28, 1.10, 1.92, 0.96) # WristLeft
        joints20[7] = (-0.32, 1.03, 1.90, 0.96) # HandLeft
        joints20[10] = (0.28, 1.10, 1.92, 0.96) # WristRight
        joints20[11] = (0.32, 1.03, 1.90, 0.96) # HandRight

        b25 = build_durango_body25(joints20, world_lms, scale=1.0)
        self.assertEqual(len(b25["joints"]), 25)
        self.assertEqual(len(b25["orientations"]), 25)
        # Neck (2) sits between SpineShoulder (20) and Head (3)
        self.assertGreater(b25["joints"][2][1], b25["joints"][20][1])
        self.assertLess(b25["joints"][2][1], b25["joints"][3][1])
        # All 25 quaternions must be unit-length
        for idx, (qx, qy, qz, qw) in enumerate(b25["orientations"]):
            norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            self.assertAlmostEqual(norm, 1.0, delta=1e-3, msg=f"Joint {idx} quaternion not unit: {norm}")
        # Lean values bounded in [-1, 1]
        lx, ly = b25["lean"]
        self.assertGreaterEqual(lx, -1.0)
        self.assertLessEqual(lx, 1.0)
        self.assertGreaterEqual(ly, -1.0)
        self.assertLessEqual(ly, 1.0)

        # Seqlock write/read verification on isolated test tagname
        tag = f"Local\\LegacyTestBody25_{id(self)}"
        shm = KinectBody25SharedMemory(tagname=tag)
        try:
            self.assertTrue(shm.is_connected)
            self.assertTrue(shm.write_bodies([b25, expand_joints20_to_body25(joints20)]))
            shm.mm.seek(0)
            raw = shm.mm.read(BODY25_SHARED_SIZE)
            magic, ver, seq, tracked_mask, ts_ms, floor_y, _pad = struct.unpack_from(BODY25_HEADER_FMT, raw, 0)
            self.assertEqual(magic, BODY25_MAGIC)
            self.assertEqual(ver, 2)
            self.assertEqual(seq % 2, 0, "Seqlock sequence must be even after commit")
            self.assertEqual(tracked_mask, 0x03, "Both 2P slots must be marked tracked")
            self.assertGreater(ts_ms, 0)
            self.assertAlmostEqual(floor_y, 0.90, delta=1e-4)
        finally:
            shm.close()

    def test_soft_move_z_step_cap_and_micro_deadzone_at_low_fps(self):
        """Even at low 18 FPS (dt=55ms), soft XY moves clamp single-tick Z spikes <= 5.5cm and avoid stick-and-snap."""
        smoother = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        self.assertAlmostEqual(smoother.VEL_DEADZONE_XY, 0.032, delta=1e-4)
        self.assertAlmostEqual(smoother.JITTER_RADIUS_XY, 0.009, delta=1e-4)

        def _pose(hx, hy, hz):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
            j[4], j[8] = (-0.20, 1.45, 2.0, 0.95), (0.20, 1.45, 2.0, 0.95)
            j[9] = (0.22, 1.18, 1.92, 0.95)
            j[10] = (hx - 0.05, hy + 0.04, hz + 0.02, 0.95)
            j[11] = (hx, hy, hz, 0.95)
            return j

        dt_low = 0.055  # 18 FPS (Maneater loaded laptop scenario)
        p0 = smoother.apply(_pose(0.30, 1.15, 1.85), dt=dt_low)
        # Gentle 4cm XY gesture with an unconfirmed -18cm MediaPipe Z jump
        p1 = smoother.apply(_pose(0.34, 1.15, 1.67), dt=dt_low)
        dz = abs(p1[11][2] - p0[11][2])
        self.assertLessEqual(dz, 0.056, f"Soft-move single-tick Z spike at 18 FPS exceeded 5.5cm cap: {dz*100:.1f}cm")
        # Gentle 2.5cm XY glide should NOT stick inside deadzone
        dx = p1[11][0] - p0[11][0]
        self.assertGreater(dx, 0.015, f"Gentle 4cm XY glide stuck in deadzone: moved only {dx*100:.1f}cm")

    def test_legacy20_x64_durango_com_pipeline_live(self):
        """Live 64-bit COM smoke test for tools/Legacy20_x64.dll (25 joints, quaternions, 30 Hz pacer, BodyIndexFrame)."""
        import json
        import os
        import struct
        import subprocess
        from sensor.kinect_shared_memory import KinectBody25SharedMemory, expand_joints20_to_body25

        if os.name != "nt" or struct.calcsize("P") != 8:
            self.skipTest("64-bit Windows required to load tools/Legacy20_x64.dll")

        dll_path = ROOT_DIR / "tools" / "Legacy20_x64.dll"
        self.assertTrue(dll_path.exists(), f"tools/Legacy20_x64.dll missing at {dll_path}")
        from tests._real_ipc import real_ipc_channels

        ipc_env = self.enterContext(real_ipc_channels(self))   # the DLL reads the real channel names
        b25 = KinectBody25SharedMemory()
        try:
            joints20 = [(0.0, 0.9, 2.0, 0.95) for _ in range(20)]
            joints20[3] = (0.0, 1.65, 2.0, 0.98)
            joints20[11] = (0.45, 1.35, 1.85, 0.97)
            b25.write_bodies([expand_joints20_to_body25(joints20)])

            probe = (
                "import ctypes, json, math, time\n"
                f"dll = ctypes.WinDLL(r'{dll_path}')\n"
                "dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]\n"
                "dll.GetDefaultKinectSensor.restype = ctypes.c_long\n"
                "def vcall(obj, idx, res, *args):\n"
                "    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0]\n"
                "    fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[idx]\n"
                "    return ctypes.WINFUNCTYPE(res, ctypes.c_void_p, *args)(fn)\n"
                "s = ctypes.c_void_p()\n"
                "assert dll.GetDefaultKinectSensor(ctypes.byref(s)) == 0 and s.value\n"
                "assert vcall(s, 6, ctypes.c_long)(s) == 0\n"
                "avail = ctypes.c_ubyte(0)\n"
                "assert vcall(s, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_ubyte))(s, ctypes.byref(avail)) == 0\n"
                "bfs = ctypes.c_void_p()\n"
                "assert vcall(s, 12, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(bfs)) == 0\n"
                "bfr = ctypes.c_void_p()\n"
                "assert vcall(bfs, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfs, ctypes.byref(bfr)) == 0\n"
                "bf = ctypes.c_void_p()\n"
                "assert vcall(bfr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfr, ctypes.byref(bf)) == 0\n"
                "bf_dup = ctypes.c_void_p()\n"
                "hr_dup = vcall(bfr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfr, ctypes.byref(bf_dup)) & 0xFFFFFFFF\n"
                "bodies = (ctypes.c_void_p * 6)()\n"
                "assert vcall(bf, 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(bf, 6, bodies) == 0\n"
                "ts = ctypes.c_int64(0)\n"
                "assert vcall(bf, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_int64))(bf, ctypes.byref(ts)) == 0\n"
                "class Joint(ctypes.Structure):\n"
                "    _fields_ = [('JointType', ctypes.c_int32), ('X', ctypes.c_float), ('Y', ctypes.c_float), ('Z', ctypes.c_float), ('TrackingState', ctypes.c_int32)]\n"
                "class JointOrientation(ctypes.Structure):\n"
                "    _fields_ = [('JointType', ctypes.c_int32), ('x', ctypes.c_float), ('y', ctypes.c_float), ('z', ctypes.c_float), ('w', ctypes.c_float)]\n"
                "j_arr = (Joint * 25)()\n"
                "o_arr = (JointOrientation * 25)()\n"
                "assert vcall(bodies[0], 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(Joint))(bodies[0], 25, j_arr) == 0\n"
                "assert vcall(bodies[0], 4, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(JointOrientation))(bodies[0], 25, o_arr) == 0\n"
                "bifs = ctypes.c_void_p(); bifr = ctypes.c_void_p(); bif = ctypes.c_void_p()\n"
                "assert vcall(s, 13, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(bifs)) == 0\n"
                "assert vcall(bifs, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bifs, ctypes.byref(bifr)) == 0\n"
                "assert vcall(bifr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bifr, ctypes.byref(bif)) == 0\n"
                "cap = ctypes.c_uint32(0); bptr = ctypes.c_void_p()\n"
                "assert vcall(bif, 4, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p))(bif, ctypes.byref(cap), ctypes.byref(bptr)) == 0\n"
                "class CameraSpacePoint(ctypes.Structure):\n"
                "    _fields_ = [('X', ctypes.c_float), ('Y', ctypes.c_float), ('Z', ctypes.c_float)]\n"
                "class ColorSpacePoint(ctypes.Structure):\n"
                "    _fields_ = [('X', ctypes.c_float), ('Y', ctypes.c_float)]\n"
                "cm = ctypes.c_void_p()\n"
                "assert vcall(s, 18, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(cm)) == 0\n"
                "clp = ColorSpacePoint()\n"
                "assert vcall(cm, 7, ctypes.c_long, CameraSpacePoint, ctypes.POINTER(ColorSpacePoint))(cm, CameraSpacePoint(j_arr[3].X, j_arr[3].Y, j_arr[3].Z), ctypes.byref(clp)) == 0\n"
                "cfs = ctypes.c_void_p(); cfr = ctypes.c_void_p(); cf = ctypes.c_void_p()\n"
                "assert vcall(s, 10, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(cfs)) == 0\n"
                "assert vcall(cfs, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(cfs, ctypes.byref(cfr)) == 0\n"
                "assert vcall(cfr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(cfr, ctypes.byref(cf)) == 0\n"
                "buf1080 = (ctypes.c_ubyte * (1920 * 1080 * 4))()\n"
                "hr_col = vcall(cf, 7, ctypes.c_long, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int32)(cf, 1920 * 1080 * 4, buf1080, 3)\n"
                "irs = ctypes.c_void_p(); irr = ctypes.c_void_p(); irf = ctypes.c_void_p()\n"
                "assert vcall(s, 14, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(irs)) == 0\n"
                "assert vcall(irs, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(irs, ctypes.byref(irr)) == 0\n"
                "assert vcall(irr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(irr, ctypes.byref(irf)) == 0\n"
                "ir_cap = ctypes.c_uint32(0); ir_ptr = ctypes.c_void_p()\n"
                "assert vcall(irf, 4, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p))(irf, ctypes.byref(ir_cap), ctypes.byref(ir_ptr)) == 0\n"
                "qnorm = math.sqrt(o_arr[11].x**2 + o_arr[11].y**2 + o_arr[11].z**2 + o_arr[11].w**2)\n"
                "out = {'avail': avail.value, 'hr_dup': hr_dup, 'ts': ts.value, 'head_y': round(j_arr[3].Y, 3), 'hr_x': round(j_arr[11].X, 3), 'tip_type': j_arr[23].JointType, 'thumb_type': j_arr[24].JointType, 'tip_state': j_arr[23].TrackingState, 'qnorm': round(qnorm, 4), 'bi_cap': cap.value, 'ir_cap': ir_cap.value, 'col_x': round(clp.X, 1), 'col_y': round(clp.Y, 1), 'hr_col': hr_col}\n"
                "vcall(irf, 2, ctypes.c_ulong)(irf); vcall(irr, 2, ctypes.c_ulong)(irr); vcall(irs, 2, ctypes.c_ulong)(irs)\n"
                "vcall(cf, 2, ctypes.c_ulong)(cf); vcall(cfr, 2, ctypes.c_ulong)(cfr); vcall(cfs, 2, ctypes.c_ulong)(cfs)\n"
                "vcall(cm, 2, ctypes.c_ulong)(cm)\n"
                "vcall(bif, 2, ctypes.c_ulong)(bif); vcall(bifr, 2, ctypes.c_ulong)(bifr); vcall(bifs, 2, ctypes.c_ulong)(bifs)\n"
                "for b in bodies:\n"
                "    if b: vcall(b, 2, ctypes.c_ulong)(b)\n"
                "vcall(bf, 2, ctypes.c_ulong)(bf); vcall(bfr, 2, ctypes.c_ulong)(bfr); vcall(bfs, 2, ctypes.c_ulong)(bfs)\n"
                "assert vcall(s, 7, ctypes.c_long)(s) == 0\n"
                "vcall(s, 2, ctypes.c_ulong)(s)\n"
                "print(json.dumps(out))\n"
            )
            proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=10, env=ipc_env)
            self.assertEqual(proc.returncode, 0, f"Legacy20_x64 COM probe failed: {proc.stderr}\n{proc.stdout}")
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(res["avail"], 1)
            self.assertEqual(res["hr_dup"], 0x8000000A, "Immediate 2nd poll must return E_PENDING (30 Hz pacer)")
            self.assertGreater(res["ts"], 0)
            self.assertAlmostEqual(res["head_y"], 0.65, delta=0.01)
            self.assertAlmostEqual(res["hr_x"], 0.45, delta=0.01)
            self.assertEqual(res["tip_type"], 23)
            self.assertEqual(res["thumb_type"], 24)
            self.assertEqual(res["tip_state"], 2, "Durango HandTipRight must be TrackingState_Tracked (2)")
            self.assertAlmostEqual(res["qnorm"], 1.0, delta=0.01)
            self.assertEqual(res["bi_cap"], 512 * 424)
            self.assertEqual(res["ir_cap"], 512 * 424)
            self.assertEqual(res["hr_col"], 0, "1920x1080 BGRA CopyConvertedFrameDataToArray must succeed")
            self.assertAlmostEqual(res["col_x"], 1050.0, delta=2.0)
            self.assertGreater(res["col_y"], 150.0)
            self.assertLess(res["col_y"], 450.0)
        finally:
            b25.close()


if __name__ == "__main__":
    unittest.main()
