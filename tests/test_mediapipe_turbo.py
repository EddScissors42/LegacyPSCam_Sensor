"""
Unit tests for MediaPipe Full Turbo Pipeline:
  - StageZoneROI (hysteresis-frozen 1P HD crop + toggle in Tracking)
  - Parallel 2P MediaPipe (num_poses=2 full-frame + concurrent 2x num_poses=1 crop workers)
  - Async Mask Offload (finalize_deferred_mask running inside AsyncBridgeImageWorker)
  - SessionLogger GPU probe import fix
"""
from __future__ import annotations

import os
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np


def _make_norm_lm(cx: float = 0.50, cy: float = 0.50, bw: float = 0.14, bh: float = 0.42):
    lms = []
    for i in range(33):
        x = cx
        y = cy
        if i == 0:  # nose
            y = cy - bh * 0.45
        elif i == 11:  # left shoulder
            x, y = cx - bw * 0.5, cy - bh * 0.25
        elif i == 12:  # right shoulder
            x, y = cx + bw * 0.5, cy - bh * 0.25
        elif i == 15:  # left wrist
            x, y = cx - bw * 0.7, cy
        elif i == 16:  # right wrist
            x, y = cx + bw * 0.7, cy
        elif i == 23:  # left hip
            x, y = cx - bw * 0.35, cy + bh * 0.08
        elif i == 24:  # right hip
            x, y = cx + bw * 0.35, cy + bh * 0.08
        elif i in (27, 29, 31):  # left ankle/foot
            x, y = cx - bw * 0.3, cy + bh * 0.48
        elif i in (28, 30, 32):  # right ankle/foot
            x, y = cx + bw * 0.3, cy + bh * 0.48
        lms.append(SimpleNamespace(x=float(x), y=float(y), z=0.0, visibility=0.95, presence=0.95))
    return lms


def _make_world_lm():
    lms = []
    for i in range(33):
        x = -0.18 if i % 2 == 1 else 0.18
        y = -0.5 + (i / 33.0)
        lms.append(SimpleNamespace(x=x, y=y, z=0.0, visibility=0.95, presence=0.95))
    return lms


class TestMediaPipeTurboPipeline(unittest.TestCase):
    def test_stage_zone_roi_freezes_inside_safe_margin_and_expands_on_edge(self):
        from skalitz.engine.tracker import SkalitzTracker

        lm_center = _make_norm_lm(cx=0.50, cy=0.52, bw=0.14, bh=0.40)
        box1, ov1 = SkalitzTracker._compute_hysteresis_stage_box(lm_center, None, 0)
        self.assertIsNotNone(box1)
        self.assertEqual(ov1, 0)

        # Small natural dance sway inside the safe margin MUST freeze the exact box (0 px drift!)
        lm_sway = _make_norm_lm(cx=0.53, cy=0.53, bw=0.14, bh=0.40)
        box2, _ = SkalitzTracker._compute_hysteresis_stage_box(lm_sway, box1, 0)
        self.assertEqual(box2, box1)

        # Stepping far right toward the edge triggers immediate clean re-centering
        lm_right = _make_norm_lm(cx=0.82, cy=0.52, bw=0.14, bh=0.40)
        box3, _ = SkalitzTracker._compute_hysteresis_stage_box(lm_right, box1, 0)
        self.assertIsNotNone(box3)
        self.assertGreater(box3[2], box1[2])

        # Floor-preservation: kneeling/crouching dancer (max_y >= 0.65) locks ry1 = 1.0
        lm_low = _make_norm_lm(cx=0.50, cy=0.72, bw=0.14, bh=0.36)
        box_low, _ = SkalitzTracker._compute_hysteresis_stage_box(lm_low, None, 0)
        self.assertIsNotNone(box_low)
        self.assertAlmostEqual(box_low[3], 1.0, places=3)

    def test_stage_zone_roi_resets_on_miss_and_respects_toggle(self):
        from skalitz.engine.tracker import SkalitzTracker

        dummy_backend = mock.MagicMock()
        dummy_backend.detect_video.return_value = []
        tr = SkalitzTracker(
            max_players=1,
            cfg={"stage_zone_roi_enabled": False, "stereo_mode": "disabled"},
            backend=dummy_backend,
        )
        tr.slots[0].last_norm_landmarks = _make_norm_lm()
        self.assertIsNone(tr._compute_dynamic_body_roi())

        tr.cfg["stage_zone_roi_enabled"] = True
        roi = tr._compute_dynamic_body_roi()
        self.assertIsNotNone(roi)

        # Any tracking miss immediately disables ROI back to full-frame
        tr._roi_miss_streak = 1
        self.assertIsNone(tr._compute_dynamic_body_roi())

    def test_parallel_2p_backend_uses_num_poses_2_and_dispatches_crops_when_separated(self):
        from skalitz.engine.tracker import SkalitzTracker
        from skalitz.types import RawPoseDetection

        # 1. Verify MediaPipePoseBackend uses exact num_poses=2 (not 3!) in 2P mode
        captured_opts = []
        with mock.patch("pose_backends.mediapipe.backend.vision.PoseLandmarker.create_from_options") as m_create:
            m_create.side_effect = lambda opts: (captured_opts.append(opts) or mock.MagicMock())
            from pose_backends.mediapipe.backend import MediaPipePoseBackend

            be = MediaPipePoseBackend(max_players=2, detection_confidence=0.50)
            self.assertEqual(len(captured_opts), 1)
            self.assertEqual(captured_opts[0].num_poses, 2)
            be.close()

        # 2. Verify SkalitzTracker dispatches detect_video_crops when 2 separated players are locked
        mock_be = mock.MagicMock()
        det_p1 = RawPoseDetection(
            world_landmarks=_make_world_lm(),
            norm_landmarks=_make_norm_lm(cx=0.50, cy=0.50, bw=0.25, bh=0.45),
            segmentation_mask=None,
        )
        det_p2 = RawPoseDetection(
            world_landmarks=_make_world_lm(),
            norm_landmarks=_make_norm_lm(cx=0.50, cy=0.50, bw=0.25, bh=0.45),
            segmentation_mask=None,
        )
        mock_be.detect_video_crops.side_effect = lambda rgb, ts, boxes: [
            (det_p1, boxes[0]),
            (det_p2, boxes[1]),
        ]
        tr = SkalitzTracker(max_players=2, cfg={"stereo_mode": "disabled"}, backend=mock_be)
        tr.slots[0].last_norm_landmarks = _make_norm_lm(cx=0.22, cy=0.52, bw=0.12, bh=0.42)
        tr.slots[1].last_norm_landmarks = _make_norm_lm(cx=0.78, cy=0.52, bw=0.12, bh=0.42)
        tr.associator.was_crowded = False

        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        tr.process_frame_multi(frame)
        mock_be.detect_video_crops.assert_called_once()
        mock_be.detect_video.assert_not_called()
        self.assertEqual(tr.frames_parallel_2p, 1)

        # 3. Verify automatic full-frame fallback when players are too close (crossover)
        mock_be.reset_mock()
        mock_be.detect_video.return_value = []
        tr.slots[0].last_norm_landmarks = _make_norm_lm(cx=0.46, cy=0.52, bw=0.12, bh=0.42)
        tr.slots[1].last_norm_landmarks = _make_norm_lm(cx=0.54, cy=0.52, bw=0.12, bh=0.42)
        tr.process_frame_multi(frame)
        mock_be.detect_video_crops.assert_not_called()
        mock_be.detect_video.assert_called_once()

    def test_async_mask_offload_runs_inside_bridge_image_worker(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker
        from skalitz.engine.player_slot import PlayerFrame, PlayerSlotState

        slot = PlayerSlotState(slot_index=0)
        pf = PlayerFrame(slot_index=0, tracked=True, center_z=2.0)
        build_threads = []

        def fake_body_mask(_lm, mw, mh):
            build_threads.append(threading.current_thread().name)
            m = np.zeros((mh, mw), dtype=np.uint8)
            m[40:180, 100:220] = 255
            return m

        slot._deferred_mask_args = (
            None,
            _make_norm_lm(),
            320,
            240,
            fake_body_mask,
            None,
            False,
            None,
            "fast",
        )
        job = slot.take_deferred_mask_job(pf)
        self.assertIsNotNone(job)
        # Mask has NOT been built yet on caller thread!
        self.assertEqual(build_threads, [])
        self.assertIsNone(pf.body_mask)

        written = []
        done_evt = threading.Event()

        class DummyBridge:
            def write_image_only(self, frame_bgr, mask, **kwargs):
                written.append((mask, kwargs))
                done_evt.set()

        worker = AsyncBridgeImageWorker(DummyBridge())
        worker.start()
        try:
            worker.submit(
                np.zeros((480, 640, 3), dtype=np.uint8),
                None,
                tracked=True,
                tracked_mask=1,
                mask_jobs=[job],
            )
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(build_threads, ["AsyncBridgeImageWorker"])
            self.assertEqual(len(written), 1)
            mask_out, _kw = written[0]
            self.assertIsNotNone(mask_out)
            self.assertEqual(mask_out.shape, (240, 320))
            self.assertGreater(int(np.count_nonzero(mask_out == 1)), 5000)
            self.assertIsNotNone(worker.get_latest_display_mask())
        finally:
            worker.stop()

    def test_session_logger_gpu_probe_uses_skalitz_module(self):
        from sensor.session_logger import SessionLogger
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            logger = SessionLogger(logs_dir=td)
            try:
                logger.initialize(wipe_old_logs=True, backup_previous=False)
                logger.log_system_environment()
                content = logger.session_log_path.read_text(encoding="utf-8", errors="ignore")
                self.assertIn("GPU / OpenCL:", content)
                self.assertNotIn("No module named 'sensor.gpu_accelerator'", content)
            finally:
                logger.close()

    def test_tracking_page_has_stage_focus_toggle(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI

        _app = QApplication.instance() or QApplication([])
        win = LegacySensorGUI(auto_discover=False)
        try:
            self.assertTrue(hasattr(win, "sw_stage_roi"))
            initial = bool(win.cfg.get("stage_zone_roi_enabled", True))
            self.assertEqual(win.sw_stage_roi.isChecked(), initial)
            win.sw_stage_roi.setChecked(not initial)
            self.assertEqual(bool(win.cfg.get("stage_zone_roi_enabled")), not initial)
            # Restore original config value so local user config is not dirtied
            win.sw_stage_roi.setChecked(initial)
        finally:
            win.close()

    def test_responsive_ps4_stereo_z_fast_frontal_jab_and_outlier_rejection(self):
        from skalitz.kinematics.calibration import SkeletonCalibrator

        cal = SkeletonCalibrator(target_height_m=1.75)
        # Build clean upright 20-joint raw skeleton with right wrist thrust forward (-Z)
        joints = [(0.0, 0.0, 0.0, 0.95) for _ in range(20)]
        joints[0] = (0.0, 0.0, 0.0, 0.95)
        joints[2] = (0.0, -0.50, 0.0, 0.95)
        joints[3] = (0.0, -0.75, 0.0, 0.95)
        joints[4] = (-0.20, -0.48, 0.0, 0.95)
        joints[8] = (0.20, -0.48, 0.0, 0.95)
        joints[14] = (-0.12, 0.85, 0.0, 0.95)
        joints[18] = (0.12, 0.85, 0.0, 0.95)
        # Right wrist (10) slightly forward in monocular MediaPipe Z (-0.12)
        joints[10] = (0.22, -0.35, -0.12, 0.90)
        cal.calibrate(joints, legs_visible=True, hips_visible=True)

        # Frame 1: High-confidence stereo confirms strong frontal jab (torso=2.20m, wrist=1.82m -> rel=-0.38m)
        stereo_coherent = {
            0: (0.0, 0.0, 2.20, 0.90),
            1: (0.0, 0.2, 2.20, 0.90),
            2: (0.0, 0.4, 2.20, 0.90),
            10: (0.2, 0.3, 1.82, 0.88),
        }
        cal.transform(joints, stereo_depths=stereo_coherent)
        # Must respond on frame 1 (req_streak=1) with responsive step (> 12 mm in 1 tick!)
        self.assertLess(cal._stereo_limb_corr[10], -0.012)

        # Outlier rejection: wild impossible stereo Z jump (+1.5m behind torso) must NOT pull wrist backward
        prev_c = cal._stereo_limb_corr[10]
        stereo_outlier = {
            0: (0.0, 0.0, 2.20, 0.90),
            10: (0.2, 0.3, 3.70, 0.95),
        }
        cal.transform(joints, stereo_depths=stereo_outlier)
        self.assertEqual(cal._stereo_limb_streak[10], 0)
        self.assertLess(abs(cal._stereo_limb_corr[10] - prev_c), 0.02)

    def test_motion_blur_fast_wrist_assist_propagates_to_hand(self):
        import cv2
        from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker

        tracker = WristOpticalFlowTracker()
        # Two textured 320x240 frames where right wrist patch shifts cleanly by +12 px in X (fast whip)
        rng = np.random.default_rng(42)
        bg = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
        frame1 = bg.copy()
        patch = rng.integers(20, 240, size=(36, 36, 3), dtype=np.uint8)
        cv2.circle(patch, (18, 18), 10, (250, 250, 250), -1)
        frame1[102:138, 192:228] = patch  # center ~(210, 120) -> norm (0.656, 0.500)
        frame2 = bg.copy()
        frame2[102:138, 204:240] = patch  # shifted +12 px -> center ~(222, 120) -> norm (0.694, 0.500)

        lm1 = _make_norm_lm(cx=0.50, cy=0.50)
        lm1[16] = SimpleNamespace(x=210.0 / 320.0, y=120.0 / 240.0, z=0.0, visibility=0.90, presence=0.90)
        joints1 = [(0.0, 0.0, 2.0, 0.90) for _ in range(20)]
        joints1[4] = (-0.20, 1.35, 2.0, 0.90)
        joints1[8] = (0.20, 1.35, 2.0, 0.90)
        joints1[10] = (0.30, 1.20, 2.0, 0.90)
        joints1[11] = (0.38, 1.20, 2.0, 0.90)

        # Seed frame 1
        tracker.refine(frame1, lm1, joints1)

        # Frame 2: motion blur drops right wrist & hand confidence to 0.54 (between 0.50 and 0.58)
        # while MediaPipe lags behind at old X=210px
        lm2 = _make_norm_lm(cx=0.50, cy=0.50)
        lm2[16] = SimpleNamespace(x=210.0 / 320.0, y=120.0 / 240.0, z=0.0, visibility=0.54, presence=0.54)
        joints2 = list(joints1)
        joints2[10] = (0.30, 1.20, 2.0, 0.54)
        joints2[11] = (0.38, 1.20, 2.0, 0.52)

        refined = tracker.refine(frame2, lm2, joints2)
        self.assertIn("right", tracker.last_assisted_sides)
        # Both wrist (10) and hand (11) moved coherently in -X Kinect space (since raw +X maps to Kinect -X)
        self.assertLess(refined[10][0], joints2[10][0])
        self.assertLess(refined[11][0], joints2[11][0])
        # Hand tip propagated cleanly (not lagging behind wrist)
        dx_w = refined[10][0] - joints2[10][0]
        dx_h = refined[11][0] - joints2[11][0]
        self.assertGreaterEqual(abs(dx_h), abs(dx_w))


if __name__ == "__main__":
    unittest.main()
