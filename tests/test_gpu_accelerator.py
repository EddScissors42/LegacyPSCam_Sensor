"""
Unit tests for Experimental GPU Acceleration (`sensor/gpu_accelerator.py`),
GPU diagnostics/telemetry in `SessionLogger`, MediaPipe GPU delegate safe fallback,
and ExperimentalPage GPU UI controls.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestGPUAccelerator(unittest.TestCase):
    """Tests GPUAccelerator hardware probe, Auto-Benchmark Guard, telemetry, and UI."""

    def test_probe_benchmark_guard_and_option_b_protocol(self):
        from skalitz.engine.gpu_accelerator import (
            GPUAccelerator,
            GPUCapabilities,
            GPUPoseBackend,
        )

        acc = GPUAccelerator()
        caps = acc.probe_hardware()
        self.assertIsInstance(caps, GPUCapabilities)
        self.assertEqual(caps.active_backend, "cpu_disabled")

        # Default disabled state keeps OpenCL off
        acc.configure(False, run_benchmark=False)
        self.assertFalse(acc.is_opencl_active)
        self.assertEqual(acc.active_backend, "cpu_disabled")

        # 5th-Thread GPU Camera Assist: on an iGPU within safe budget (3.5 ms <= 8.0 ms),
        # activates opencl_aux (30 Hz Eco Cap) while keeping sync pose preprocess on fast CPU!
        acc.caps.opencl_available = True
        acc.caps.device_name = "Mock Integrated GPU"
        acc.caps.device_type = "iGPU"
        acc.caps.bench_ran = True
        acc.caps.bench_cpu_ms = 3.52
        acc.caps.bench_gpu_ms = 3.5
        acc.caps.bench_speedup = 1.006
        acc.configure(True, run_benchmark=False)
        self.assertEqual(acc.active_backend, "opencl_aux")
        self.assertFalse(acc.is_opencl_active)  # sync pose path stays on fast CPU
        self.assertTrue(acc.is_opencl_aux_active)  # 5th thread active!
        self.assertEqual(acc.caps.aux_cap_hz, 30)
        tone, txt = acc.get_ui_status_summary()
        self.assertEqual(tone, "ok")
        self.assertIn("Active", txt)
        self.assertIn("Eco Mode", txt)

        # A GPU slower than the CPU never runs the assist, even inside the time budget
        acc.caps.bench_cpu_ms = 0.80
        acc.caps.bench_gpu_ms = 1.17
        acc.caps.bench_speedup = 0.69
        acc.configure(True, run_benchmark=False)
        self.assertEqual(acc.active_backend, "cpu_fallback")
        self.assertFalse(acc.is_opencl_aux_active)

        # Auto-Benchmark Guard: when GPU exceeds safe aux budget (> 8.0 ms on iGPU), must select cpu_fallback
        acc.caps.bench_gpu_ms = 14.5
        acc.caps.bench_speedup = 0.14
        acc.configure(True, run_benchmark=False)
        self.assertEqual(acc.active_backend, "cpu_fallback")
        self.assertFalse(acc.is_opencl_aux_active)
        tone, txt = acc.get_ui_status_summary()
        self.assertEqual(tone, "warn")
        self.assertIn("Using CPU", txt)

        # Option B extension hook: custom neural backend satisfies GPUPoseBackend protocol
        class _DummyDirectMLBackend:
            @property
            def name(self) -> str:
                return "onnx_directml"

            def is_available(self) -> bool:
                return True

            def warmup(self) -> None:
                pass

            def infer(self, frame_rgb, timestamp_ms):
                return None

            def close(self) -> None:
                pass

        dummy = _DummyDirectMLBackend()
        self.assertIsInstance(dummy, GPUPoseBackend)
        acc.register_neural_backend(dummy)
        self.assertIs(acc.get_neural_backend(), dummy)
        self.assertEqual(acc.caps.neural_backend, "onnx_directml")

    def test_preprocess_cpu_and_opencl_error_fallback(self):
        from skalitz.engine.gpu_accelerator import GPUAccelerator

        acc = GPUAccelerator()
        acc.configure(False, run_benchmark=False)
        frame = np.full((800, 1280, 3), 120, dtype=np.uint8)
        frame[:, :, 0] = 30  # B
        frame[:, :, 2] = 210  # R

        bgr_out, rgb_out, ms = acc.preprocess_for_inference(frame, 640, 400)
        self.assertEqual(bgr_out.shape, (400, 640, 3))
        self.assertEqual(rgb_out.shape, (400, 640, 3))
        self.assertGreaterEqual(ms, 0.0)
        # Verify BGR -> RGB channel swap occurred
        self.assertEqual(int(rgb_out[10, 10, 0]), 210)
        self.assertEqual(int(rgb_out[10, 10, 2]), 30)
        self.assertEqual(acc.frames_cpu, 1)

        # Simulate runtime OpenCL failure during preprocess -> graceful fallback to CPU
        acc.caps.active_backend = "opencl"
        with mock.patch.object(cv2, "UMat", side_effect=cv2.error("mock ocl error")):
            bgr2, rgb2, _ = acc.preprocess_for_inference(frame, 640, 400)
        self.assertEqual(rgb2.shape, (400, 640, 3))
        self.assertEqual(acc.fallback_count, 1)
        self.assertEqual(acc.frames_cpu, 2)

        # Stereo remap CPU fallback returns valid array
        map_x = np.repeat(np.arange(64, dtype=np.float32)[None, :], 48, axis=0)
        map_y = np.repeat(np.arange(48, dtype=np.float32)[:, None], 64, axis=1)
        small = np.zeros((48, 64, 3), dtype=np.uint8)
        acc.caps.active_backend = "cpu_disabled"
        remapped = acc.remap_stereo(small, map_x, map_y, cache_key="test_eye")
        self.assertEqual(remapped.shape, (48, 64, 3))
        self.assertEqual(acc.stereo_remap_cpu, 1)

        acc.record_inference_time(12.5)
        snap = acc.get_telemetry_snapshot()
        self.assertAlmostEqual(snap["last_infer_ms"], 12.5, places=2)
        self.assertIn("gpu_backend", {"gpu_backend": snap["active_backend"]})

    def test_session_logger_gpu_diagnostics_and_csv_columns(self):
        from sensor.session_logger import SessionLogger, TELEMETRY_CSV_HEADER
        from skalitz.engine.gpu_accelerator import GPUAccelerator

        self.assertIn(",gpu_backend,gpu_preproc_ms,infer_ms,", TELEMETRY_CSV_HEADER)
        self.assertTrue(TELEMETRY_CSV_HEADER.strip().endswith("coasting,missing_joints"))

        with tempfile.TemporaryDirectory(prefix="legacy_gpu_log_") as td:
            logger = SessionLogger(logs_dir=td)
            logger.initialize(wipe_old_logs=True, backup_previous=False)
            logger.log_system_environment()

            acc = GPUAccelerator()
            acc.probe_hardware()
            acc.record_mediapipe_probe(False, "NotImplementedError: GPU processing is disabled in build flags")
            acc.record_inference_time(9.4)
            logger.log_gpu_diagnostics(acc.get_telemetry_snapshot(), event_label="Unit Test GPU Init")

            logger.start_telemetry_tracking(source="camera", song_name="GPUTestSong")
            logger.record_telemetry_sample(
                ts_ms=1700000001000,
                source="camera",
                is_tracked=True,
                cam_fps=60.0,
                infer_fps=58.5,
                gpu_backend="opencl",
                gpu_preproc_ms=1.42,
                infer_ms=9.40,
            )
            logger.stop_telemetry_tracking({"gpu_backend": "opencl"})
            logger.close()

            log_txt = Path(td, "session.log").read_text(encoding="utf-8")
            self.assertIn("GPU / OpenCL:", log_txt)
            self.assertIn("[GPU", log_txt)
            self.assertIn("Unit Test GPU Init", log_txt)
            self.assertIn("MediaPipe GPU Delegate", log_txt)

            with open(Path(td, "session_telemetry.csv"), "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["gpu_backend"], "opencl")
            self.assertAlmostEqual(float(rows[0]["gpu_preproc_ms"]), 1.42, places=2)
            self.assertAlmostEqual(float(rows[0]["infer_ms"]), 9.40, places=2)

    def test_pose_tracker_safe_mediapipe_gpu_probe_and_config_default(self):
        from pose_backends import create_pose_backend
        from sensor.config_manager import DEFAULT_CONFIG
        from skalitz.engine.tracker import PoseTracker
        from skalitz.engine.gpu_accelerator import get_gpu_accelerator

        self.assertIn("gpu_acceleration_enabled", DEFAULT_CONFIG)
        self.assertIs(DEFAULT_CONFIG["gpu_acceleration_enabled"], False)

        # Even when gpu_acceleration_enabled=True on Windows (where MediaPipe disables GPU),
        # PoseTracker must cleanly fall back to CPU without raising!
        tracker = PoseTracker(
            cfg={"gpu_acceleration_enabled": True, "pose_model": "lite"}, backend_factory=create_pose_backend
        )
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            tracked, _, _, _ = tracker.process_frame(dummy)
            self.assertFalse(tracked)
            acc = get_gpu_accelerator()
            self.assertIsNotNone(acc.caps.mp_gpu_supported)
            self.assertGreater(acc.last_infer_ms, 0.0)
        finally:
            tracker.close()

    def test_experimental_page_gpu_acceleration_controls_and_dark_mode(self):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        import ui

        app = QApplication.instance() or QApplication([])
        win = ui.LegacySensorQtGUI(auto_discover=False)
        try:
            exp = win.experimental_page
            self.assertTrue(hasattr(exp, "chk_gpu_accel"))
            self.assertTrue(hasattr(exp, "lbl_gpu_status"))
            self.assertIs(exp.chk_gpu_accel.isChecked(), bool(win.cfg.get("gpu_acceleration_enabled", False)))

            for tone in ("neutral", "ok", "warn"):
                exp.set_gpu_status(tone, f"Status {tone}")
                self.assertEqual(exp.lbl_gpu_status.text(), f"Status {tone}")

            win._apply_theme(True)
            exp.set_gpu_status("ok", "Active (OpenCL)")
            self.assertIn(ui.PALETTE_DARK["status_ok_bg"], exp.lbl_gpu_status.styleSheet())
            win._apply_theme(False)
            self.assertIn(ui.PALETTE_LIGHT["status_ok_bg"], exp.lbl_gpu_status.styleSheet())
        finally:
            win.controller.cleanup()
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
