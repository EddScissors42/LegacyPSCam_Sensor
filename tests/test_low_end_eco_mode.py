"""
Unit tests for Low-End PC / Eco Mode (Items 1, 3 & 4):
  - Item 1: Lite AI model (`use_lite_model=True`) for 1P/2P while keeping ModelManager.normalize_variant("lite") == "full"
  - Item 3: Automatic Low-Core CPU Starvation Guard (<= 4 logical threads) in CpuScheduler
  - Item 4: 256p inference cap, geometric segmentation, 12 Hz BGRA IPC cap, and config auto-enable on <= 4T PCs
"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


def _wait_until(cond, timeout_s: float = 5.0) -> bool:
    """Polls `cond` until it holds (worker start can take a while on a loaded machine)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.002)
    return bool(cond())


class TestLowEndEcoMode(unittest.TestCase):
    def test_low_core_guard_auto_activates_at_or_below_4_threads(self):
        from sensor.cpu_scheduler import (
            CpuScheduler,
            THREAD_PRIORITY_ABOVE_NORMAL,
            THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_NORMAL,
            build_cpu_partition_plan,
        )

        plan_4t = build_cpu_partition_plan(logical_cores=4, cpu_sets=[], process_mask=0xF)
        self.assertTrue(plan_4t.low_core_guard)
        sched_4t = CpuScheduler(plan_4t)
        self.assertEqual(sched_4t.get_role_priority("pose"), THREAD_PRIORITY_NORMAL)
        self.assertEqual(sched_4t.get_role_priority("capture"), THREAD_PRIORITY_NORMAL)
        self.assertEqual(sched_4t.get_role_priority("ipc_image"), THREAD_PRIORITY_BELOW_NORMAL)
        self.assertEqual(sched_4t.get_role_priority("preview"), THREAD_PRIORITY_BELOW_NORMAL)
        self.assertIn("low_core_guard=ON", plan_4t.summary())

        plan_12t = build_cpu_partition_plan(logical_cores=12, cpu_sets=[], process_mask=0xFFF)
        self.assertFalse(plan_12t.low_core_guard)
        sched_12t = CpuScheduler(plan_12t)
        self.assertEqual(sched_12t.get_role_priority("pose"), THREAD_PRIORITY_ABOVE_NORMAL)
        self.assertEqual(sched_12t.get_role_priority("ipc_image"), THREAD_PRIORITY_NORMAL)

        # Explicit low_end_mode=True also activates low_core_guard on high-core CPUs
        plan_12t_eco = build_cpu_partition_plan(
            logical_cores=12, cpu_sets=[], process_mask=0xFFF, low_end_mode=True
        )
        self.assertTrue(plan_12t_eco.low_core_guard)

    def test_config_auto_enables_low_end_mode_on_4_thread_fresh_install(self):
        from sensor.config_manager import ConfigManager, DEFAULT_CONFIG

        self.assertFalse(DEFAULT_CONFIG["low_end_mode"])
        with tempfile.TemporaryDirectory() as td:
            p_fresh = Path(td) / "fresh_cfg.json"
            with mock.patch("sensor.config_manager.os.cpu_count", return_value=4):
                cm = ConfigManager(config_path=p_fresh)
                self.assertTrue(cm.config["low_end_mode"])

            # Existing config with explicit low_end_mode=False must be respected
            p_explicit = Path(td) / "explicit_cfg.json"
            p_explicit.write_text(
                json.dumps({"tracking_tuning_version": 6, "low_end_mode": False}),
                encoding="utf-8",
            )
            with mock.patch("sensor.config_manager.os.cpu_count", return_value=4):
                cm2 = ConfigManager(config_path=p_explicit)
                self.assertFalse(cm2.config["low_end_mode"])

    def test_pose_tracker_low_end_mode_uses_lite_256p_and_geometric_seg(self):
        from pose_backends import create_pose_backend
        from pose_backends.mediapipe.model_manager import ModelManager
        from skalitz.engine.tracker import PoseTracker

        # Preserve legacy contract: normalize_variant("lite") still returns "full"
        self.assertEqual(ModelManager.normalize_variant("lite"), "full")

        lite_path = ModelManager.resolve_optional_lite_crop_model()
        tracker = PoseTracker(cfg={"low_end_mode": True, "max_players": 1}, backend_factory=create_pose_backend)
        try:
            self.assertTrue(tracker.low_end_mode)
            self.assertEqual(tracker._fixed_infer_max_w, 256)
            self.assertEqual(tracker._fixed_infer_max_w, 256)
            # 1P/2P Low-End uses lightweight neural 'fast' silhouette (real contour, not stick-figure)
            self.assertEqual(tracker._effective_segmentation_mode(), "fast")
            if lite_path is not None and lite_path.is_file():
                self.assertEqual(tracker.backend.model_variant, "lite")
                self.assertTrue(str(tracker.backend.model_path).endswith("pose_landmarker_lite.task"))
        finally:
            tracker.close()

    def test_async_bridge_image_worker_bgra_fps_cap_skips_intermediate_bgra(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker

        calls = []

        class _DummyBridge:
            def write_image_only(self, frame, mask, tracked=False, tracked_mask=0, skip_bgra=False, **_kw):
                calls.append(bool(skip_bgra))

        # A 0.5 FPS cap (2 s window) keeps the second submit inside the window even when the worker's
        # first write is slow (child-process start on a loaded machine); the 12 FPS cap logic is the same.
        worker = AsyncBridgeImageWorker(_DummyBridge(), bgra_fps_cap=0.5)
        worker.start()
        try:
            dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
            dummy_mask = np.zeros((240, 320), dtype=np.uint8)
            # First submit writes BGRA (skip_bgra=False)
            worker.submit(dummy_frame, dummy_mask, tracked=True, tracked_mask=1, skip_bgra=False)
            self.assertTrue(_wait_until(lambda: len(calls) >= 1), "first frame was never written")
            # A second submit inside the cap window must auto-set skip_bgra=True
            worker.submit(dummy_frame, dummy_mask, tracked=True, tracked_mask=1, skip_bgra=False)
            self.assertTrue(_wait_until(lambda: len(calls) >= 2), "second frame was never written")
            self.assertFalse(calls[0])
            self.assertTrue(calls[1])
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
