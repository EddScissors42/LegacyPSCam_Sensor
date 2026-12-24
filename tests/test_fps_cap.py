"""Tracking rate cap: the pose loop takes one camera frame per slot of an even 30 Hz grid."""
import random
import unittest

from skalitz.engine.async_pipeline import AsyncPoseWorker
from sensor.config_manager import DEFAULT_CONFIG


def _worker(cap: float) -> AsyncPoseWorker:
    w = AsyncPoseWorker.__new__(AsyncPoseWorker)
    w._cap_period = (1.0 / cap) if cap > 0 else 0.0
    w._next_cap_due = 0.0
    w.fps_cap_skips = 0
    return w


class TestFpsCap(unittest.TestCase):
    def _taken(self, w, stamps):
        return [t for t in stamps if w._take_capped_frame(t)]

    def test_60hz_camera_gives_a_steady_30(self):
        rng = random.Random(1)
        stamps = [100.0 + i / 60.0 + rng.uniform(-0.002, 0.002) for i in range(600)]
        taken = self._taken(_worker(30.0), stamps)
        self.assertEqual(len(taken), 300)
        gaps = [b - a for a, b in zip(taken, taken[1:], strict=False)]
        self.assertTrue(all(0.028 <= g <= 0.039 for g in gaps), (min(gaps), max(gaps)))

    def test_30hz_webcam_keeps_every_frame(self):
        rng = random.Random(2)
        stamps = [50.0 + i / 30.0 + rng.uniform(-0.004, 0.004) for i in range(300)]
        self.assertEqual(len(self._taken(_worker(30.0), stamps)), 300)

    def test_slow_frames_are_never_held_back(self):
        stamps = [10.0 + i * 0.045 for i in range(100)]  # a 22 Hz pose loop
        self.assertEqual(len(self._taken(_worker(30.0), stamps)), 100)

    def test_cap_off_takes_everything(self):
        stamps = [i / 60.0 for i in range(120)]
        self.assertEqual(len(self._taken(_worker(0.0), stamps)), 120)

    def test_default_is_30(self):
        self.assertEqual(float(DEFAULT_CONFIG["tracking_fps_cap"]), 30.0)


if __name__ == "__main__":
    unittest.main()
