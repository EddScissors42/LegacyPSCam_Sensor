"""
Regression tests for SkalitzTracker bookkeeping bugs:
  1. 2P with both dancers in view drops a finished second-player probe instead of keeping it, so its
     (old) detection is not read once a dancer leaves.
"""
from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace
import time
import unittest

from skalitz.engine.tracker import LEFT_SHOULDER, RIGHT_SHOULDER, SkalitzTracker


def _dancer(cx: float, vis: float = 0.95, h: float = 0.75):
    lms = [SimpleNamespace(x=cx, y=0.15 + h * i / 32.0, z=0.0, visibility=vis, presence=vis) for i in range(33)]
    lms[LEFT_SHOULDER] = SimpleNamespace(x=cx + 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    lms[RIGHT_SHOULDER] = SimpleNamespace(x=cx - 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    return SimpleNamespace(norm_landmarks=lms, world_landmarks=lms, segmentation_mask=None)


class _ProbeBackend:
    name = "mock_probe"
    relay_worker_count = 2

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def submit_video_relay(self, image_rgb, timestamp_ms):
        fut: Future = Future()
        fut.set_result(([], 10.0))
        return fut

    def submit_second_player_probe(self, image_rgb, timestamp_ms):
        fut: Future = Future()
        fut.set_result([])
        return fut

    def close(self) -> None:
        pass


class TestStaleProbeIn2P(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = SkalitzTracker(max_players=2, backend=_ProbeBackend(), cfg={"_target_fps": 60.0})

    def tearDown(self) -> None:
        self.tracker.close()

    def test_a_probe_finished_while_two_dancers_are_in_view_is_dropped(self):
        tr = self.tracker
        # A probe sent while one dancer was followed saw the second one at x=0.70; it finished, but by the
        # time it is read both dancers are tracked (2P, nothing left to look for)
        stale: Future = Future()
        stale.set_result([_dancer(0.70)])
        tr._solo_probe_future = stale
        tr._probe_streak = 1   # an earlier probe hit waits for its confirmation
        tr.slots[0].last_norm_landmarks = _dancer(0.30).norm_landmarks
        tr.slots[0]._dt_since_detection = 0.0
        tr.slots[1].last_norm_landmarks = _dancer(0.70).norm_landmarks
        tr.slots[1]._dt_since_detection = 0.0
        self.assertFalse(tr._solo_2p_relay_allowed())
        self.assertIsNone(tr._solo_probe_future, "the finished probe is dropped, not kept for later")

        # Much later the second dancer leaves: the old probe must not confirm a "newcomer" where they stood
        tr.slots[1].reset(reset_identity=True)
        tr._duo_hold_until = 0.0
        self.assertTrue(tr._solo_2p_relay_allowed(), "one dancer again: back to the fast relay path")
        self.assertEqual(tr._path_counts["probe_hits"], 0)
        self.assertEqual(tr._squad_seed, [])
        self.assertEqual(tr._squad_seed_frames, 0)
        self.assertLess(tr._duo_hold_until, time.perf_counter())

    def test_a_probe_still_running_is_kept(self):
        tr = self.tracker
        running: Future = Future()
        tr._solo_probe_future = running
        for i, cx in enumerate((0.30, 0.70)):
            tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
            tr.slots[i]._dt_since_detection = 0.0
        self.assertFalse(tr._solo_2p_relay_allowed())
        self.assertIs(tr._solo_probe_future, running)

    def test_3p_still_reads_the_probe_with_two_dancers_in_view(self):
        tr = SkalitzTracker(max_players=3, backend=_ProbeBackend(), cfg={"_target_fps": 60.0})
        try:
            done: Future = Future()
            done.set_result([_dancer(0.85)])
            tr._solo_probe_future = done
            tr._probe_streak = 1
            for i, cx in enumerate((0.20, 0.50)):
                tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
                tr.slots[i]._dt_since_detection = 0.0
            self.assertFalse(tr._solo_2p_relay_allowed())
            self.assertIsNone(tr._solo_probe_future)
            self.assertEqual(tr._path_counts["probe_hits"], 1, "3P: the probe looks for a third dancer")
            self.assertEqual(tr._squad_seed_frames, tr.SQUAD_SEED_FRAMES)
        finally:
            tr.close()


if __name__ == "__main__":
    unittest.main()
