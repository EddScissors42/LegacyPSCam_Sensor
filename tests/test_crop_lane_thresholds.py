"""
2P with both dancers, pipelined: consecutive frames go to crop lane 0 (the slot detectors) and lanes 1..
in turn, so one dancer's crops alternate between them. All of them must use the same MediaPipe
thresholds; the floor-move tuning (pres_c 0.28..0.45, track_c 0.22..0.38) had reached lane 0 only.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODEL = REPO / "models" / "pose_landmarker_full.task"


class _Fake:
    def close(self):
        pass


class TestCropLaneThresholds(unittest.TestCase):
    def setUp(self):
        try:
            from pose_backends.mediapipe.backend import MediaPipePoseBackend
        except Exception as exc:  # pragma: no cover - mediapipe missing
            raise unittest.SkipTest(f"MediaPipe unavailable: {exc}") from exc
        if not MODEL.is_file():
            raise unittest.SkipTest("MediaPipe model not available")
        self.cls = MediaPipePoseBackend
        self.calls = []

        def _fake_create(_be, **kw):
            self.calls.append(kw)
            return _Fake(), "CPU"

        patcher = mock.patch.object(self.cls, "_create_single_landmarker", _fake_create)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _thresholds(self, build):
        self.calls.clear()
        build()
        got = {(round(c["det_c"], 6), round(c["pres_c"], 6), round(c["track_c"], 6)) for c in self.calls}
        self.assertEqual(len(got), 1)
        return got.pop()

    def test_every_lane_uses_the_slot_thresholds(self):
        for players in (2, 4):
            for conf in (0.30, 0.50, 0.62, 0.80):
                be = self.cls(model_path=MODEL, use_segmentation=False, cpu_threads=1, max_players=players,
                              detection_confidence=conf)
                try:
                    slots = self._thresholds(lambda be=be: be._discard_detectors(*be._build_slot_detectors(2)[:2]))
                    lanes = self._thresholds(lambda be=be: be._discard_crop_lanes(be._build_crop_lanes(2)))
                    self.assertEqual(lanes, slots, f"{players}P, detection_confidence={conf}")
                    _det, pres, track = slots
                    self.assertTrue(0.28 <= pres <= 0.45 and 0.22 <= track <= 0.38)
                finally:
                    be.close()


if __name__ == "__main__":
    unittest.main()
