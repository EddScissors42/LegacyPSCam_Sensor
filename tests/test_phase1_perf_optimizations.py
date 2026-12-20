"""
Regression & performance-contract tests for Phase 1 Skalitz & MediaPipe optimizations:
  1. Zero-copy 1P Relay ring buffers (no aliasing between Frame N and Frame N+1, buffer reuse on N+2).
  2. Parallel 2P partial-miss handling (no synchronous double-inference spike on 1st partial miss).
  3. 80x60 neural mask remapping in `segmentation_mode="fast"` (16x smaller than 320x240) + `geometric` mode.
  4. Shared per-frame luma cache in `WristOpticalFlowTracker.refine()`.
  5. Stereo `skip_non_arm_lk=True` sub-pixel triangulation + SIMD zero-alloc `draw_multi_player_silhouettes()`.
"""
from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace
import time
import unittest

import numpy as np

from skalitz.engine.tracker import SkalitzTracker
from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker
from skalitz.overlay import TrackingOverlay
from skalitz.types import RawPoseDetection
from skalitz.vision.stereo_matcher import StereoDepthEngine


def _make_dummy_landmarks(cx: float = 0.5, cy: float = 0.5):
    """Creates 33 minimal valid MediaPipe landmarks centered at (cx, cy)."""
    lms = []
    for i in range(33):
        dx = -0.05 if i % 2 == 1 else 0.05
        dy = (i - 16) * 0.015
        lms.append(
            SimpleNamespace(
                x=max(0.05, min(0.95, cx + dx)),
                y=max(0.05, min(0.95, cy + dy)),
                z=0.0,
                visibility=0.95,
                presence=0.95,
            )
        )
    return lms


class _DummySegMask:
    def __init__(self, h: int = 64, w: int = 64, fill: float = 0.9) -> None:
        self._arr = np.full((h, w), fill, dtype=np.float32)

    def numpy_view(self) -> np.ndarray:
        return self._arr


class _MockRelayBackend:
    name = "mock_relay_p1"

    def __init__(self) -> None:
        self.submitted_ids = []
        self.submitted_vals = []
        self.reconfigured_seg = []

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def submit_video_relay(self, image_rgb, timestamp_ms):
        self.submitted_ids.append(id(image_rgb))
        self.submitted_vals.append(int(image_rgb[0, 0, 0]))
        fut: Future = Future()
        fut.set_result(([], 8.0))
        return fut

    def reconfigure(self, **kwargs):
        self.reconfigured_seg.append(kwargs.get("use_segmentation"))

    def close(self) -> None:
        pass


class _MockPartialMiss2PBackend:
    name = "mock_2p_partial"
    supports_bgr_crops = True

    def __init__(self) -> None:
        self.crop_calls = 0
        self.full_calls = 0
        self.last_src_is_bgr = None
        self.last_max_crop_w = None
        self.crop_responses = []

    def detect_video_crops(self, image_rgb, timestamp_ms, crop_boxes, *, max_crop_w=256, src_is_bgr=False):
        self.crop_calls += 1
        self.last_src_is_bgr = src_is_bgr
        self.last_max_crop_w = max_crop_w
        if self.crop_responses:
            return self.crop_responses.pop(0)
        return [(None, box) for box in crop_boxes]

    def detect_video(self, image_rgb, timestamp_ms):
        self.full_calls += 1
        return []

    def close(self) -> None:
        pass


class TestPhase1PerfOptimizations(unittest.TestCase):
    def test_zero_copy_1p_relay_isolates_n_and_n1_and_reuses_on_n2(self):
        backend = _MockRelayBackend()
        tracker = SkalitzTracker(max_players=1, backend=backend, cfg={"_target_fps": 60.0})
        try:
            f0 = np.full((240, 320, 3), 30, dtype=np.uint8)
            f1 = np.full((240, 320, 3), 120, dtype=np.uint8)
            f2 = np.full((240, 320, 3), 210, dtype=np.uint8)

            j0 = tracker.prepare_relay_job(f0, capture_ts=time.perf_counter())
            j1 = tracker.prepare_relay_job(f1, capture_ts=time.perf_counter())
            self.assertIsNotNone(j0)
            self.assertIsNotNone(j1)
            # Frame 0 and Frame 1 must use distinct ring buffers (no in-flight aliasing)
            self.assertNotEqual(backend.submitted_ids[0], backend.submitted_ids[1])
            self.assertNotEqual(backend.submitted_vals[0], backend.submitted_vals[1])

            tracker.finalize_relay_job(j0)
            j2 = tracker.prepare_relay_job(f2, capture_ts=time.perf_counter())
            self.assertIsNotNone(j2)
            # Frame 2 must reuse Ring Slot 0 zero-copy!
            self.assertEqual(backend.submitted_ids[2], backend.submitted_ids[0])
            tracker.finalize_relay_job(j1)
            tracker.finalize_relay_job(j2)
        finally:
            tracker.close()

    def test_parallel_2p_partial_miss_skips_same_frame_double_inference(self):
        backend = _MockPartialMiss2PBackend()
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg={"_target_fps": 60.0})
        try:
            # Force _compute_parallel_2p_crops to return 2 valid boxes
            boxes = [(0.05, 0.1, 0.45, 0.9), (0.55, 0.1, 0.95, 0.9)]
            tracker._compute_parallel_2p_crops = lambda: boxes  # type: ignore[method-assign]

            det0 = RawPoseDetection(
                world_landmarks=_make_dummy_landmarks(0.5, 0.5),
                norm_landmarks=_make_dummy_landmarks(0.5, 0.5),
                segmentation_mask=_DummySegMask(),
            )
            # 1st partial miss: slot 0 valid, slot 1 None -> must NOT call detect_video() synchronously!
            backend.crop_responses.append([(det0, boxes[0]), (None, boxes[1])])
            frame = np.full((480, 800, 3), 80, dtype=np.uint8)
            tracker.process_frame_multi(frame)

            self.assertEqual(backend.crop_calls, 1)
            self.assertEqual(backend.full_calls, 0, "1st partial miss must not trigger synchronous double-inference spike")
            self.assertTrue(backend.last_src_is_bgr)
            self.assertEqual(backend.last_max_crop_w, 256)
            self.assertGreater(tracker._parallel_2p_miss_cooldown, 0)

            # 2nd consecutive partial miss -> must fall back synchronously to full-frame detect_video()
            backend.crop_responses.append([(det0, boxes[0]), (None, boxes[1])])
            tracker.process_frame_multi(frame)
            self.assertEqual(backend.crop_calls, 2)
            self.assertEqual(backend.full_calls, 1, "2nd consecutive partial miss should fall back to full-frame")
        finally:
            tracker.close()

    def test_fast_mode_remaps_crop_mask_at_80x60_and_geometric_disables_neural_seg(self):
        backend = _MockRelayBackend()
        tracker = SkalitzTracker(
            max_players=1,
            backend=backend,
            cfg={"segmentation_mode": "fast"},
        )
        try:
            nlm = _make_dummy_landmarks(0.5, 0.5)
            seg = _DummySegMask(64, 64, fill=0.9)
            _, r_seg_fast = tracker._remap_crop_detection(nlm, seg, (0.2, 0.1, 0.8, 0.9))
            self.assertIsNotNone(r_seg_fast)
            self.assertEqual(r_seg_fast.numpy_view().shape, (60, 80))

            # Accurate mode still remaps at full 320x240
            tracker.update_settings(cfg={"segmentation_mode": "accurate"})
            self.assertEqual(backend.reconfigured_seg[-1], True)
            _, r_seg_acc = tracker._remap_crop_detection(nlm, seg, (0.2, 0.1, 0.8, 0.9))
            self.assertEqual(r_seg_acc.numpy_view().shape, (240, 320))

            # Geometric mode disables neural segmentation on backend and skips mask remap
            tracker.update_settings(cfg={"segmentation_mode": "geometric"})
            self.assertEqual(tracker.segmentation_mode, "geometric")
            self.assertEqual(backend.reconfigured_seg[-1], False)
            _, r_seg_geo = tracker._remap_crop_detection(nlm, seg, (0.2, 0.1, 0.8, 0.9))
            self.assertIsNone(r_seg_geo)
        finally:
            tracker.close()

    def test_shared_luma_cache_reused_across_slots(self):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        joints = [(0.0, 0.0, 2.2, 0.95) for _ in range(20)]

        # 1. Calm separated wrists (sep >= 0.25) -> lazy skip path populates and shares "snap"
        nlm_calm = _make_dummy_landmarks(0.5, 0.5)
        nlm_calm[15].x, nlm_calm[15].y = 0.30, 0.50
        nlm_calm[16].x, nlm_calm[16].y = 0.70, 0.50
        t0 = WristOpticalFlowTracker()
        t1 = WristOpticalFlowTracker()
        shared_snap_cache = {"snap": None, "gray": None}

        t0.refine(frame, nlm_calm, joints, shared_luma_cache=shared_snap_cache)
        snap_first = shared_snap_cache["snap"]
        self.assertIsNotNone(snap_first)
        t1.refine(frame, nlm_calm, joints, shared_luma_cache=shared_snap_cache)
        self.assertIs(shared_snap_cache["snap"], snap_first)
        self.assertIs(t0._prev_luma_snap, t1._prev_luma_snap)

        # 2. Close/crossing wrists (sep < 0.18) -> active flow path populates and shares "gray"
        nlm_cross = _make_dummy_landmarks(0.5, 0.5)
        nlm_cross[15].x, nlm_cross[15].y = 0.46, 0.50
        nlm_cross[16].x, nlm_cross[16].y = 0.54, 0.50
        shared_gray_cache = {"snap": None, "gray": None}

        t0.refine(frame, nlm_cross, joints, shared_luma_cache=shared_gray_cache)
        gray_first = shared_gray_cache["gray"]
        self.assertIsNotNone(gray_first)
        t1.refine(frame, nlm_cross, joints, shared_luma_cache=shared_gray_cache)
        self.assertIs(shared_gray_cache["gray"], gray_first)

    def test_stereo_skip_non_arm_lk_and_overlay_simd_silhouettes(self):
        # 1. StereoDepthEngine supports skip_non_arm_lk=True cleanly
        eng = StereoDepthEngine()
        self.assertTrue(getattr(eng, "_supports_skip_non_arm_lk", False))
        rng = np.random.default_rng(42)
        left = rng.integers(30, 220, (240, 320, 3), dtype=np.uint8)
        # Shift right image by 14 px disparity
        right = np.roll(left, -14, axis=1)
        joints_2d = {0: (150.0, 120.0, 0.95), 6: (120.0, 110.0, 0.95)}
        res_fast = eng.triangulate_sparse_joints(left, right, joints_2d, skip_non_arm_lk=True)
        res_full = eng.triangulate_sparse_joints(left, right, joints_2d, skip_non_arm_lk=False)
        self.assertIn(0, res_fast)
        self.assertIn(6, res_fast)
        self.assertAlmostEqual(res_fast[0][2], res_full[0][2], delta=0.15)
        eng.close()

        # 2. TrackingOverlay.draw_multi_player_silhouettes reuses _p_mask_buf via cv2.compare
        ov = TrackingOverlay()
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        idx_mask = np.zeros((240, 320), dtype=np.uint8)
        idx_mask[60:180, 40:120] = 1
        idx_mask[60:180, 200:280] = 2

        out1 = ov.draw_multi_player_silhouettes(canvas.copy(), idx_mask)
        buf_id_1 = id(ov._p_mask_buf)
        out2 = ov.draw_multi_player_silhouettes(canvas.copy(), idx_mask)
        self.assertEqual(id(ov._p_mask_buf), buf_id_1)
        self.assertGreater(int(np.count_nonzero(out1)), 0)
        self.assertEqual(int(np.count_nonzero(out1)), int(np.count_nonzero(out2)))


if __name__ == "__main__":
    unittest.main()
