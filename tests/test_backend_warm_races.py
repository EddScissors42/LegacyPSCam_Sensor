"""
Races between `MediaPipePoseBackend.reconfigure()` / `close()` and the background builds (`MPWarm-*`).
No real landmarker is built: `_create_single_landmarker` is replaced by a fake.
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODEL = REPO / "models" / "pose_landmarker_full.task"


def _backend_cls():
    try:
        from pose_backends.mediapipe.backend import MediaPipePoseBackend
    except Exception as exc:  # pragma: no cover - mediapipe missing
        raise unittest.SkipTest(f"MediaPipe unavailable: {exc}") from exc
    if not MODEL.is_file():
        raise unittest.SkipTest("MediaPipe model not available")
    return MediaPipePoseBackend


class _FakeLandmarker:
    def __init__(self, **params):
        self.params = params
        self.closed = False
        self.seen_ts = []

    def detect_for_video(self, _img, ts):
        if self.closed:
            raise RuntimeError("landmarker used after close()")
        if self.seen_ts and ts <= self.seen_ts[-1]:
            # What MediaPipe VIDEO mode does with a non-increasing timestamp
            raise ValueError(f"Input timestamp must be monotonically increasing ({ts} after {self.seen_ts[-1]})")
        self.seen_ts.append(ts)
        return mock.MagicMock(pose_world_landmarks=[], pose_landmarks=[], segmentation_masks=[])

    def close(self):
        self.closed = True


class TestReconfigureRestartsWarmup(unittest.TestCase):
    def setUp(self):
        self.cls = _backend_cls()
        self.gate = threading.Event()
        self.phase = [0]
        self.built = []

        def _fake_create(_be, **kw):
            # Builds started before reconfigure() (phase 0, on a helper thread) hang until the gate opens
            if self.phase[0] == 0 and threading.current_thread().name.startswith("MPWarm"):
                self.gate.wait(10.0)
            det = _FakeLandmarker(**kw)
            self.built.append(det)
            return det, "CPU"

        patcher = mock.patch.object(self.cls, "_create_single_landmarker", _fake_create)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.gate.set)

    def _make(self, **kw):
        be = self.cls(model_path=MODEL, use_segmentation=False, cpu_threads=1, background_warmup=True, **kw)
        self.addCleanup(be.close)
        return be

    def test_reconfigure_prewarms_the_new_config_while_old_builds_are_still_running(self):
        be = self._make(max_players=2)  # starts the slots + probe builds, which hang
        self.phase[0] = 1
        be.reconfigure(max_players=4, detection_confidence=0.5, use_segmentation=False)
        self.gate.set()  # the stale builds finish now and must be discarded
        be.wait_warm()
        # Without touching any hot path (crops_ready, detect_video_crops...), the new config is ready
        self.assertTrue(be._slots_ready(), "the 4P crop detectors were pre-built after reconfigure()")
        self.assertEqual(len(be._slot_detectors), 4)
        self.assertIsNotNone(be._probe_detector)
        stale = [d for d in self.built if d.closed]
        self.assertGreaterEqual(len(stale), 3, "the 2P slot pair and the old probe were closed, not installed")
        self.assertTrue(all(not d.closed for d in be._slot_detectors))

    def test_a_stale_failed_build_does_not_delay_the_new_one(self):
        be = self._make(max_players=1)
        release = threading.Event()
        calls = []

        def _stale():
            release.wait(10.0)
            raise RuntimeError("old config failed")

        be._warm("x", _stale, lambda b: None, lambda b: None)
        be._cancel_warm("x")  # what close() does
        release.set()
        be.wait_warm()
        be._warm("x", lambda: calls.append(1) or 1, lambda b: None, lambda b: None)
        be.wait_warm()
        self.assertEqual(calls, [1], "a build that failed for a cancelled config sets no retry delay")


if __name__ == "__main__":
    unittest.main()
