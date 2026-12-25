"""
Extra MediaPipe landmarkers are built on a helper thread (`background_warmup`), so the pose thread never
freezes for the 0.4-1.6 s a build takes. Before, the first 4P crop (e.g. a second pose showing up while
the dancer crouched) stopped tracking for ~1.6 s, then ~1.6 s more for the 2P lanes, and the dancer was
dropped from the game.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODEL = REPO / "models" / "pose_landmarker_full.task"


def _backend(**kw):
    try:
        from pose_backends.mediapipe.backend import MediaPipePoseBackend
    except Exception as exc:  # pragma: no cover - mediapipe missing
        raise unittest.SkipTest(f"MediaPipe unavailable: {exc}") from exc
    if not MODEL.is_file():
        raise unittest.SkipTest("MediaPipe model not available")
    return MediaPipePoseBackend(model_path=MODEL, use_segmentation=False, cpu_threads=1, **kw)


class TestBackgroundWarmup(unittest.TestCase):
    def test_multi_crops_never_build_on_the_calling_thread(self):
        be = _backend(max_players=4, background_warmup=True)
        try:
            # The constructor already started the crop detectors and the probe in the background
            t0 = time.perf_counter()
            ready_now = be.crops_ready()
            frame = np.zeros((400, 640, 3), np.uint8)
            out = be.detect_video_crops(frame, 10, [(0.0, 0.0, 0.5, 1.0)], src_is_bgr=True, slot_indices=[0])
            lanes_now = be._ensure_crop_lanes(2)
            be.submit_second_player_probe(np.zeros((240, 320, 3), np.uint8), 11)
            self.assertLess(time.perf_counter() - t0, 0.3, "no landmarker was built on this thread")
            if not ready_now:
                self.assertEqual(out, [])
            self.assertFalse(lanes_now)
            be.wait_warm()
            self.assertTrue(be.crops_ready())
            self.assertEqual(len(be._slot_detectors), 4)
            self.assertIsNotNone(be.submit_second_player_probe(np.zeros((240, 320, 3), np.uint8), 12))
            be._ensure_crop_lanes(2)  # starts the lanes
            be.wait_warm()
            self.assertTrue(be._ensure_crop_lanes(2))
            self.assertEqual(len(be._extra_crop_lanes), 2)
            out = be.detect_video_crops(frame, 20, [(0.0, 0.0, 0.5, 1.0)], src_is_bgr=True, slot_indices=[0])
            self.assertEqual(len(out), 1)
        finally:
            be.close()
        self.assertEqual(be._slot_detectors, [])
        self.assertIsNone(be._probe_detector)

    def test_relay_falls_back_until_built(self):
        be = _backend(max_players=1, background_warmup=True)
        try:
            rgb = np.zeros((240, 320, 3), np.uint8)
            t0 = time.perf_counter()
            self.assertIsNone(be.submit_video_relay(rgb, 10), "the caller infers synchronously meanwhile")
            self.assertLess(time.perf_counter() - t0, 0.3)
            be.wait_warm()
            fut = be.submit_video_relay(rgb, 11)
            self.assertIsNotNone(fut)
            self.assertEqual(fut.result(timeout=30)[0], [])
        finally:
            be.close()

    def test_low_fps_switch_keeps_the_old_landmarker_until_the_new_one_is_ready(self):
        be = _backend(max_players=1, background_warmup=True)
        try:
            first = be.detector
            t0 = time.perf_counter()
            self.assertTrue(be.set_low_fps_tracking(True))
            self.assertLess(time.perf_counter() - t0, 0.3)
            self.assertTrue(be.low_fps_tracking)
            rgb = np.zeros((240, 320, 3), np.uint8)
            be.detect_video(rgb, 10)  # still works during the build
            be.wait_warm()
            self.assertIsNot(be.detector, first)
            self.assertAlmostEqual(be._pres_c, 0.38)
            self.assertIn(first, be._retired_detectors)
            be.detect_video(rgb, 20)  # the pose thread closes the old one
            self.assertEqual(be._retired_detectors, [])
        finally:
            be.close()

    def test_close_during_a_build_drops_its_result(self):
        be = _backend(max_players=2, background_warmup=True)
        be.close()  # the slot/probe builds started by the constructor are still running
        be.wait_warm()
        self.assertEqual(be._slot_detectors, [])
        self.assertIsNone(be._probe_detector)

    def test_failed_build_waits_before_retrying(self):
        be = _backend(max_players=1, background_warmup=True)
        calls = []

        def _boom():
            calls.append(1)
            raise RuntimeError("no model")

        try:
            be._warm("x", _boom, lambda b: None, lambda b: None)
            be.wait_warm()
            be._warm("x", _boom, lambda b: None, lambda b: None)
            be.wait_warm()
            self.assertEqual(len(calls), 1)
        finally:
            be.close()

    def test_factory_turns_it_on(self):
        from unittest import mock

        import pose_backends.mediapipe.backend as be_mod
        from pose_backends import create_pose_backend

        seen = []
        with mock.patch.object(be_mod, "MediaPipePoseBackend", lambda **kw: seen.append(kw)):
            create_pose_backend({})
            create_pose_backend({"background_model_warmup": False})
        self.assertTrue(seen[0]["background_warmup"])
        self.assertFalse(seen[1]["background_warmup"])


class TestTrackerSkipsCropsWhileBuilding(unittest.TestCase):
    def test_crop_plans_wait_for_the_backend(self):
        from skalitz.engine.tracker import SkalitzTracker

        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.backend = SimpleNamespace(crops_ready=lambda: False)
        self.assertFalse(tr._crops_ready())
        tr.backend = SimpleNamespace(crops_ready=lambda: True)
        self.assertTrue(tr._crops_ready())
        tr.backend = SimpleNamespace()  # backends without the method
        self.assertTrue(tr._crops_ready())


if __name__ == "__main__":
    unittest.main()
