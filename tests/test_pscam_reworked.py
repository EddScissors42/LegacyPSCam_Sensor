"""
Unit tests for PlayStation Camera — Reworked (Experimental GPU DirectML / OpenCL Pose Engine)
and dedicated PlayStation 4 Camera hardware/stereo upgrades.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class TestPSCamReworked(unittest.TestCase):
    def test_simcc_subpixel_decoding_and_halpe26_to_mediapipe33(self):
        from pose_backends.onnx_dml.backend import (
            decode_simcc_keypoints,
            map_halpe26_to_mediapipe33,
        )

        # Synthetic SimCC vectors for 26 Halpe keypoints (crop 192x256 -> 384x512 bins)
        sx = np.zeros((1, 26, 384), dtype=np.float32)
        sy = np.zeros((1, 26, 512), dtype=np.float32)
        # Put nose (0) at (96.0, 40.0) -> bins (192, 80), with slight sub-pixel bias right
        sx[0, 0, 191] = 2.0
        sx[0, 0, 192] = 6.0
        sx[0, 0, 193] = 4.0
        sy[0, 0, 80] = 6.0
        # Shoulders (5, 6), elbows (7, 8), wrists (9, 10), hips (11, 12), ankles (15, 16), feet (20, 21, 24, 25)
        pts = {
            5: (70, 90), 6: (122, 90),
            7: (54, 130), 8: (138, 130),
            9: (44, 165), 10: (148, 165),
            11: (78, 155), 12: (114, 155),
            13: (76, 200), 14: (116, 200),
            15: (74, 240), 16: (118, 240),
            20: (70, 250), 21: (122, 250),
            24: (75, 246), 25: (117, 246),
        }
        for k, (x, y) in pts.items():
            sx[0, k, x * 2] = 5.5
            sy[0, k, y * 2] = 5.5

        coords, scores = decode_simcc_keypoints(sx, sy, simcc_split_ratio=2.0)
        self.assertEqual(coords.shape, (26, 2))
        self.assertEqual(scores.shape, (26,))
        # Nose X should be refined slightly > 96.0 due to asymmetric weights (2, 6, 4)
        self.assertGreater(coords[0, 0], 96.0)
        self.assertLess(coords[0, 0], 96.2)
        self.assertAlmostEqual(float(coords[0, 1]), 40.0, places=3)

        norm_lms, world_lms = map_halpe26_to_mediapipe33(coords, scores, img_w=640, img_h=480)
        self.assertEqual(len(norm_lms), 33)
        self.assertEqual(len(world_lms), 33)
        # Left/Right wrist & extrapolated index fingers should have valid visibility & normalized coords
        self.assertGreater(norm_lms[15].visibility, 0.5)
        self.assertGreater(norm_lms[19].visibility, 0.5)
        self.assertGreater(norm_lms[31].visibility, 0.5)  # Halpe-26 BigToe -> FOOT_INDEX
        self.assertGreater(norm_lms[29].visibility, 0.5)  # Halpe-26 Heel -> HEEL
        for lm in norm_lms:
            self.assertGreaterEqual(lm.x, 0.0)
            self.assertLessEqual(lm.x, 1.0)
            self.assertGreaterEqual(lm.y, 0.0)
            self.assertLessEqual(lm.y, 1.0)

    def test_yolox_person_box_decoder_nms(self):
        from pose_backends.onnx_dml.backend import decode_yolox_person_boxes

        # Pre-decoded [x0, y0, x1, y1, score] format with 2 overlapping boxes and 1 distinct box
        raw = np.array(
            [
                [50.0, 20.0, 180.0, 320.0, 0.92],
                [55.0, 25.0, 175.0, 315.0, 0.80],  # suppressed by NMS
                [240.0, 30.0, 360.0, 330.0, 0.88],
                [10.0, 10.0, 20.0, 20.0, 0.10],    # below threshold
            ],
            dtype=np.float32,
        )
        boxes = decode_yolox_person_boxes(raw, ratio=0.5, img_w=1280, img_h=800, score_thr=0.35)
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(boxes[0][0], 100.0, places=1)
        self.assertAlmostEqual(boxes[1][0], 480.0, places=1)

    def test_factory_restricts_reworked_strictly_to_pscam_and_falls_back_cleanly(self):
        from pose_backends import create_pose_backend
        from pose_backends.mediapipe.backend import MediaPipePoseBackend

        # 1. Webcam with pscam_reworked_enabled=True MUST still use MediaPipePoseBackend
        with mock.patch("pose_backends.mediapipe.backend.MediaPipePoseBackend") as mp_cls:
            mp_cls.return_value = mock.MagicMock(spec=MediaPipePoseBackend)
            create_pose_backend({"camera_mode": "webcam", "pscam_reworked_enabled": True})
            mp_cls.assert_called_once()

        # 2. Phone Camera with pscam_reworked_enabled=True MUST still use MediaPipePoseBackend
        with mock.patch("pose_backends.mediapipe.backend.MediaPipePoseBackend") as mp_cls:
            mp_cls.return_value = mock.MagicMock(spec=MediaPipePoseBackend)
            create_pose_backend({"camera_mode": "phone_cam", "pscam_reworked_enabled": True})
            mp_cls.assert_called_once()

        # 3. PS4 Camera with pscam_reworked_enabled=True tries OnnxDirectMLPoseBackend and falls back safely if unavailable
        with (
            mock.patch(
                "pose_backends.onnx_dml.backend.OnnxDirectMLPoseBackend",
                side_effect=RuntimeError("offline test"),
            ) as onnx_cls,
            mock.patch("pose_backends.mediapipe.backend.MediaPipePoseBackend") as mp_cls,
        ):
            mp_cls.return_value = mock.MagicMock(spec=MediaPipePoseBackend)
            create_pose_backend(
                {
                    "camera_mode": "pscam",
                    "pscam_reworked_enabled": True,
                    "pscam_reworked_allow_download": False,
                }
            )
            onnx_cls.assert_called_once()
            mp_cls.assert_called_once()

    def test_ps4_hw_pts_cadence_lock_stabilizes_jitter(self):
        from sensor.camera_capture import LatestFrameCamera

        cam = LatestFrameCamera.__new__(LatestFrameCamera)
        cam._pts_prev_raw = None
        cam._pts_ticks_per_sec = None
        cam._pts_locked_ts = None
        cam._pts_cal_samples = []

        # Simulate 48 MHz OV580 clock at 60 FPS (800,000 ticks/frame = 16.667 ms)
        pts = 10_000_000
        host = 100.0
        dt_ideal = 1.0 / 60.0
        ticks_per_frame = 800_000

        # Calibration window (8 frames)
        for _ in range(9):
            cam._apply_hw_pts_cadence_lock(pts, host)
            pts += ticks_per_frame
            host += dt_ideal

        self.assertIsNotNone(cam._pts_ticks_per_sec)
        self.assertAlmostEqual(cam._pts_ticks_per_sec, 48_000_000.0, delta=500_000.0)

        # Inject +7 ms USB scheduling jitter on host clock; hardware PTS delta stays exact 16.667 ms
        t_prev = cam._pts_locked_ts
        t_locked = cam._apply_hw_pts_cadence_lock(pts, host + 0.007)
        effective_dt = t_locked - t_prev
        # PLL rejects >90% of the +7 ms host jitter
        self.assertLess(abs(effective_dt - dt_ideal), 0.001)

    def test_stereo_depth_foreground_mask_retro_pixelated_fallback(self):
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        # Synthetic 160x100 stereo depth map with dancer at 2.0 m in center and wall at 4.0 m
        depth = np.full((100, 160), 4.0, dtype=np.float32)
        depth[20:85, 55:105] = 2.0
        eng._bg_depth_cache = depth

        mask_pix = eng.extract_depth_foreground_mask(
            target_w=320,
            target_h=240,
            ref_z_m=2.0,
            pixelated_grid=(80, 60),
        )
        self.assertIsNotNone(mask_pix)
        self.assertEqual(mask_pix.shape, (240, 320))
        self.assertGreater(int(np.count_nonzero(mask_pix)), 5000)
        # Pure 4x4 retro pixel blocks
        blocks = mask_pix.reshape(60, 4, 80, 4)
        self.assertTrue(np.all(blocks == blocks[:, :1, :, :1]))

    def test_model_manager_rejects_corrupt_html_or_tiny_files(self):
        from pose_backends.onnx_dml.model_manager import PSCamReworkedModelManager

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rtmpose_m_halpe26.onnx"
            p.write_bytes(b"<html>404 Not Found</html>")
            self.assertFalse(PSCamReworkedModelManager.validate_onnx_file(p, "rtmpose_halpe26"))
            self.assertFalse(PSCamReworkedModelManager.are_models_cached(cache_dir=Path(td)))

    def test_experimental_page_has_pscam_reworked_toggle(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.pages.experimental_page import ExperimentalPage

        app = QApplication.instance() or QApplication([])
        _ = app
        toggled_events = []
        removed_events = []
        page = ExperimentalPage(
            pscam_reworked_enabled=False,
            on_pscam_reworked_toggled=lambda v: toggled_events.append(v),
            on_remove_pscam_reworked_models=lambda: removed_events.append(True),
        )
        self.assertTrue(hasattr(page, "chk_pscam_reworked"))
        self.assertTrue(hasattr(page, "lbl_pscam_reworked_status"))
        self.assertTrue(hasattr(page, "pscam_reworked_progress_bar"))
        self.assertTrue(hasattr(page, "btn_remove_pscam_reworked_model"))
        self.assertFalse(page.chk_pscam_reworked.isChecked())
        self.assertTrue(page.btn_remove_pscam_reworked_model.isHidden())

        page.chk_pscam_reworked.setChecked(True)
        self.assertEqual(toggled_events, [True])

        page.set_pscam_reworked_status("ok", "Active for PS4 Camera • DirectML GPU")
        self.assertIn("DirectML GPU", page.lbl_pscam_reworked_status.text())

        page.set_pscam_reworked_model_state("downloading", "Downloading...", 45, "RTMPose-m — 12.0 MB")
        self.assertFalse(page.pscam_reworked_progress_wrap.isHidden())
        self.assertTrue(page.btn_remove_pscam_reworked_model.isHidden())
        self.assertEqual(page.pscam_reworked_progress_bar.value(), 45)

        page.set_pscam_reworked_model_state("installed", "Models installed (47.0 MB)")
        self.assertTrue(page.pscam_reworked_progress_wrap.isHidden())
        self.assertFalse(page.btn_remove_pscam_reworked_model.isHidden())
        page.btn_remove_pscam_reworked_model.click()
        self.assertEqual(removed_events, [True])

        page.set_pscam_reworked_checked(False)
        self.assertFalse(page.chk_pscam_reworked.isChecked())
        page.close()


if __name__ == "__main__":
    unittest.main()
