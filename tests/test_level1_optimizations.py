"""
Unit tests for Level 1 Tracking Optimizations:
  1. Atomic PS4 Stereo Pair Sync + Event-Driven Wakeup (`frame_streamer.py`, `camera_capture.py`)
  2. GPU Preprocess `need_bgr=False` & Fused RGB-Only Gamma LUT (`gpu_accelerator.py`)
  3. Z-Buffered Left->Right Disparity Warping (`stereo_matcher.py`)
  4. 2P Shared SGBM Depth Map (independent per-player Z gating) (`stereo_matcher.py`)
  5. Occluded Arm Rescue with Clean Arm Template Cache (`stereo_matcher.py`)
  6. Pose-First IPC Callback Ordering before Mask Generation (`tracker.py`, `player_slot.py`)
  7. Coasting `body25` Emission for Legacy20 (`player_slot.py`)
"""
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sensor.ps4_backend.constants import EYE_LEFT, EYE_RIGHT, find_isp_geometry
from sensor.ps4_backend.frame_streamer import PS4CameraBackend
from sensor.camera_capture import LatestFrameCamera
from skalitz.engine.gpu_accelerator import GPUAccelerator
from skalitz.engine.player_slot import PlayerSlotState
from skalitz.engine.tracker import SkalitzTracker
from skalitz.types import RawPoseDetection
from skalitz.vision.stereo_matcher import StereoDepthEngine


class _FakeLandmark:
    def __init__(self, x, y, z=0.0, vis=0.95):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.visibility = float(vis)
        self.presence = float(vis)


def _make_standing_pose(cx: float = 0.50):
    norm = [_FakeLandmark(cx, 0.50, 0.0, 0.95) for _ in range(33)]
    world = [_FakeLandmark(0.0, 0.0, 0.0, 0.95) for _ in range(33)]
    # Nose, shoulders, elbows, wrists, hands, hips, knees, ankles, feet
    coords_n = {
        0: (cx, 0.18),
        11: (cx + 0.08, 0.32), 12: (cx - 0.08, 0.32),
        13: (cx + 0.14, 0.44), 14: (cx - 0.14, 0.44),
        15: (cx + 0.18, 0.56), 16: (cx - 0.18, 0.56),
        17: (cx + 0.19, 0.58), 18: (cx - 0.19, 0.58),
        19: (cx + 0.19, 0.59), 20: (cx - 0.19, 0.59),
        21: (cx + 0.17, 0.57), 22: (cx - 0.17, 0.57),
        23: (cx + 0.06, 0.56), 24: (cx - 0.06, 0.56),
        25: (cx + 0.06, 0.74), 26: (cx - 0.06, 0.74),
        27: (cx + 0.06, 0.90), 28: (cx - 0.06, 0.90),
        31: (cx + 0.07, 0.93), 32: (cx - 0.07, 0.93),
    }
    coords_w = {
        0: (0.0, -0.70, 0.0),
        11: (0.18, -0.45, 0.0), 12: (-0.18, -0.45, 0.0),
        13: (0.30, -0.18, 0.0), 14: (-0.30, -0.18, 0.0),
        15: (0.38, 0.05, 0.0), 16: (-0.38, 0.05, 0.0),
        17: (0.40, 0.09, 0.0), 18: (-0.40, 0.09, 0.0),
        19: (0.40, 0.10, 0.0), 20: (-0.40, 0.10, 0.0),
        21: (0.37, 0.08, 0.0), 22: (-0.37, 0.08, 0.0),
        23: (0.11, 0.02, 0.0), 24: (-0.11, 0.02, 0.0),
        25: (0.11, 0.44, 0.0), 26: (-0.11, 0.44, 0.0),
        27: (0.11, 0.84, 0.0), 28: (-0.11, 0.84, 0.0),
        31: (0.12, 0.90, -0.05), 32: (-0.12, 0.90, -0.05),
    }
    for idx, (x, y) in coords_n.items():
        norm[idx] = _FakeLandmark(x, y, 0.0, 0.95)
    for idx, (x, y, z) in coords_w.items():
        world[idx] = _FakeLandmark(x, y, z, 0.95)
    return world, norm


class TestLevel1Optimizations(unittest.TestCase):
    def test_ps4_backend_atomic_synced_pair_and_event_wakeup(self):
        backend = PS4CameraBackend(target_w=640, target_h=400, target_fps=60, eye=EYE_RIGHT)
        backend.running = True
        geom = find_isp_geometry(640, 400, 60)

        # Build synthetic raw ISP buffer with distinct luma on Left (Y=40) vs Right (Y=200)
        raw = np.zeros(geom.frame_bytes, dtype=np.uint8)
        rows = raw[: geom.eye_h * geom.row_bytes].reshape(geom.eye_h, geom.row_bytes)
        left_slice = rows[:, geom.left_offset : geom.left_offset + geom.eye_w * 2]
        right_slice = rows[:, geom.right_offset : geom.right_offset + geom.eye_w * 2]
        left_slice[:, 0::2] = 40   # Y plane Left
        left_slice[:, 1::2] = 128  # UV neutral
        right_slice[:, 0::2] = 200  # Y plane Right
        right_slice[:, 1::2] = 128

        backend._publish_raw_frame(raw, geom, pts=123456)
        self.assertTrue(backend.wait_for_new_frame(timeout=0.05))

        pair = backend.read_synced_pair(only_new=True)
        self.assertIsNotNone(pair)
        pri_bgr, sec_mono, pts, seq, cap_perf = pair
        self.assertEqual(pts, 123456)
        self.assertEqual(seq, 1)
        self.assertGreater(cap_perf, 0.0)
        self.assertEqual(pri_bgr.shape, (geom.eye_h, geom.eye_w, 3))
        self.assertEqual(sec_mono.shape, (geom.eye_h, geom.eye_w))
        # Primary = Right (bright ~200), Secondary = Left (dark ~40)
        self.assertGreater(float(pri_bgr.mean()), 150.0)
        self.assertAlmostEqual(float(sec_mono.mean()), 40.0, delta=2.0)

        # Subsequent only_new=True must return None until another frame arrives
        self.assertIsNone(backend.read_synced_pair(only_new=True))

    def test_latest_frame_camera_read_synced(self):
        cam = object.__new__(LatestFrameCamera)
        import threading
        cam.lock = threading.Lock()
        cam.latest_frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        cam.latest_secondary_mono = np.full((240, 320), 55, dtype=np.uint8)
        cam.last_read_secondary_mono = None
        cam.latest_ret = True
        cam.latest_capture_ts = 10.5
        cam.last_read_capture_ts = None
        cam.frame_seq = 7
        cam.last_consumed_seq = 0
        cam.measured_fps = 60.0
        cam.ps4_eye = EYE_RIGHT
        cam.ps4_backend = None

        ret, pri, sec, fps = cam.read_synced(only_new=True)
        self.assertTrue(ret)
        self.assertEqual(fps, 60.0)
        self.assertEqual(int(pri[0, 0, 0]), 120)
        self.assertEqual(int(sec[0, 0]), 55)
        self.assertEqual(cam.last_read_capture_ts, 10.5)
        # Second only_new read returns False
        ret2, pri2, sec2, _ = cam.read_synced(only_new=True)
        self.assertFalse(ret2)
        self.assertIsNone(pri2)
        self.assertIsNone(sec2)

    def test_gpu_preprocess_need_bgr_false_and_fused_lut(self):
        acc = GPUAccelerator()
        acc.configure(False)  # deterministic CPU path test
        frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        lut = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** 0.6 * 255.0, 0, 255).astype(np.uint8)
        bgr_out, rgb_out, _ = acc.preprocess_for_inference(
            frame, 320, 240, gamma_lut=lut, need_bgr=False
        )
        # Original frame & bgr_out must remain untouched (raw 40), while rgb_out gets brightened LUT
        self.assertEqual(int(frame[0, 0, 0]), 40)
        self.assertEqual(int(bgr_out[0, 0, 0]), 40)
        self.assertEqual(int(rgb_out[0, 0, 0]), int(lut[40]))
        self.assertGreater(int(rgb_out[0, 0, 0]), 70)

    def test_stereo_z_buffer_foreground_wins(self):
        # Foreground at x_l=60, disp=20 -> lands at x_r=40
        # Background at x_l=45, disp=5  -> also lands at x_r=40
        disp = np.zeros((20, 100), dtype=np.float32)
        disp[10, 60] = 20.0  # closer foreground
        disp[10, 45] = 5.0   # farther background
        valid = disp > 1.0
        disp_r = StereoDepthEngine._warp_disp_left_to_right(disp, valid)
        self.assertAlmostEqual(float(disp_r[10, 40]), 20.0, places=3)

    def test_stereo_shared_2p_depth_map_independent_z(self):
        engine = StereoDepthEngine()
        # Inject a known synthetic 160x100 depth map:
        # Left half = 2.0m (P1), Right half = 2.8m (P2), Top strip = 4.0m (wall)
        depth_map = np.full((100, 160), 4.0, dtype=np.float32)
        depth_map[20:95, 10:70] = 2.0
        depth_map[20:95, 90:150] = 2.8
        engine._bg_depth_cache = depth_map
        engine._bg_depth_align_right = True
        engine._bg_mask_tick = 1  # avoid immediate refresh on cadence=6

        dummy = np.zeros((200, 320), dtype=np.uint8)
        mask_p1 = engine.compute_confirmed_background_mask_cached(
            dummy, dummy, player_z_m=2.0, target_w=160, target_h=100, margin_m=0.45, cadence=6, align_to_right=True
        )
        mask_p2 = engine.compute_confirmed_background_mask_cached(
            dummy, dummy, player_z_m=2.8, target_w=160, target_h=100, margin_m=0.45, cadence=6, align_to_right=True
        )
        # For P1 (2.0m): P1 region (y=50, x=40) must NOT be background (0); wall (y=5, x=40) MUST be background (255)
        self.assertEqual(int(mask_p1[50, 40]), 0)
        self.assertEqual(int(mask_p1[5, 40]), 255)
        # For P2 (2.8m): P2 region (y=50, x=120) must NOT be background (0); P1 region IS outside P2 envelope (255)
        self.assertEqual(int(mask_p2[50, 120]), 0)
        self.assertEqual(int(mask_p2[50, 40]), 255)

    def test_stereo_occluded_arm_rescue_uses_cached_template(self):
        engine = StereoDepthEngine()
        rng = np.random.default_rng(42)
        h, w = 240, 320
        # Textured clean arm patch (13x13)
        arm_patch = rng.integers(30, 225, size=(13, 13), dtype=np.uint8)
        # Secondary eye (left) contains the arm at u_l = u_r + 24 (disparity=24 px)
        u_r, v_r, disp_true = 140, 120, 24
        mono_left = np.full((h, w), 20, dtype=np.uint8)
        mono_left[v_r - 6 : v_r + 7, u_r + disp_true - 6 : u_r + disp_true + 7] = arm_patch
        # Primary eye (right) is occluded by a flat torso (different texture!) at (u_r, v_r)
        mono_right = np.full((h, w), 90, dtype=np.uint8)

        # Pre-seed clean arm cache as if triangulate_sparse_joints saw wrist (joint 10) cleanly 50ms ago
        engine._arm_patch_cache[10] = (arm_patch.copy(), time.perf_counter())
        engine.calibrator.update_resolution(w, h)
        expected_z = (engine.calibrator.fx * engine.baseline_m) / float(disp_true)

        rescued = engine.rescue_occluded_arm_depth(
            mono_left,
            mono_right,
            joints_2d={10: (float(u_r), float(v_r), 0.18)},  # low vis in occluded primary eye
            existing_depths={},
            parent_z_m=expected_z,
            primary_eye="right",
        )
        self.assertIn(10, rescued)
        self.assertAlmostEqual(rescued[10][2], expected_z, delta=0.05)

    def test_pose_first_callback_runs_before_mask_generation(self):
        world, norm = _make_standing_pose(0.50)

        class _FakeBackend:
            def detect_video(self, img_rgb, ts_ms):
                return [RawPoseDetection(world_landmarks=world, norm_landmarks=norm, segmentation_mask=None)]

            def close(self):
                pass

        tracker = SkalitzTracker(backend=_FakeBackend(), max_players=1, cfg={"entry_confirm_frames": 1})
        events = []

        orig_mask_fn = tracker.slots[0]._build_exact_player_mask

        def _wrapped_mask(*args, **kwargs):
            events.append("mask_built")
            return orig_mask_fn(*args, **kwargs)

        tracker.slots[0]._build_exact_player_mask = _wrapped_mask

        def _on_pose_ready(players_out, t_mask):
            events.append(("pose_ready", t_mask, players_out[0].body_mask is None))

        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        res = tracker.process_frame_multi(frame, on_pose_ready=_on_pose_ready)

        self.assertEqual(res.tracked_mask, 1)
        self.assertIsNotNone(res.player_index_mask)
        self.assertIsNotNone(res.players[0].body_mask)
        self.assertGreaterEqual(len(events), 2)
        self.assertEqual(events[0][0], "pose_ready")
        self.assertEqual(events[0][1], 1)
        self.assertTrue(events[0][2])  # mask was deferred when pose_ready fired
        self.assertEqual(events[1], "mask_built")
        tracker.close()

    def test_coasting_emits_body25(self):
        slot = PlayerSlotState(slot_index=0, cfg={"entry_confirm_frames": 1})
        world, norm = _make_standing_pose(0.50)
        joints_3d = [(0.0, 0.0, 2.0, 0.95) for _ in range(20)]
        joints_2d = [(320, 240, 0.95) for _ in range(20)]
        mask = np.zeros((240, 320), dtype=np.uint8)
        slot.person_lock.record_valid_frame(joints_3d, joints_2d, mask, norm_landmarks=norm, dt=0.033)
        slot.last_norm_landmarks = norm

        pf = slot.handle_missing(dt=0.033, frame_w=640, frame_h=480, is_crowded=False, is_two_player=False)
        self.assertIsNotNone(pf)
        self.assertTrue(pf.coasting)
        self.assertIsNotNone(pf.body25)
        self.assertEqual(len(pf.body25["joints"]), 25)
        self.assertEqual(len(pf.body25["orientations"]), 25)


if __name__ == "__main__":
    unittest.main()
