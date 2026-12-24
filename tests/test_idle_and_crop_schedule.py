"""Idle mode (empty, still room) and the fair 3P/4P crop scheduler."""
import unittest
from collections import Counter
from types import SimpleNamespace
from typing import List
from unittest import mock

import numpy as np

from skalitz.engine.tracker import SkalitzTracker
from skalitz.types import RawPoseDetection


class _EmptyRoomBackend:
    """Full-picture search that finds nobody (or one dancer once `dancer` is set)."""
    name = "mock"
    model_variant = "full"

    def __init__(self) -> None:
        self.calls = 0
        self.dancer = False

    def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
        self.calls += 1
        if not self.dancer:
            return []
        lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        for i, (x, y) in {0: (.50, .20), 11: (.40, .35), 12: (.60, .35), 23: (.43, .62), 24: (.57, .62),
                          27: (.44, .88), 28: (.56, .88)}.items():
            lm[i] = SimpleNamespace(x=x, y=y, z=0.0, visibility=0.95, presence=0.95)
        return [RawPoseDetection(world_landmarks=lm, norm_landmarks=lm, segmentation_mask=None)]

    def reconfigure(self, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _tracker(backend, **cfg):
    return SkalitzTracker(max_players=1, cfg={"_target_fps": 60.0, "entry_confirm_frames": 1, "single_person_lock": False,
                                         "segmentation_mode": "fast", **cfg}, backend=backend)


class TestIdleMode(unittest.TestCase):
    def _run(self, tracker, frame, clock, seconds, fps=60.0):
        for _ in range(int(seconds * fps)):
            clock.t += 1.0 / fps
            tracker.process_frame_multi(frame, capture_ts=clock.t)

    def test_still_empty_room_searches_four_times_a_second_after_the_wait(self):
        backend = _EmptyRoomBackend()
        tracker = _tracker(backend)
        clock = _Clock()
        frame = np.full((480, 640, 3), 90, np.uint8)
        with mock.patch("skalitz.engine.tracker.time.perf_counter", clock):
            self._run(tracker, frame, clock, tracker.IDLE_AFTER_S)
            self.assertGreaterEqual(backend.calls, int(tracker.IDLE_AFTER_S * 60) - 2, "searched every frame before idle")
            before = backend.calls
            self._run(tracker, frame, clock, 5.0)
            idle_calls = backend.calls - before
        self.assertTrue(tracker.idle_active)
        self.assertLessEqual(idle_calls, 5.0 * tracker.IDLE_DETECT_HZ + 2)
        self.assertGreaterEqual(idle_calls, 5.0 * tracker.IDLE_DETECT_HZ - 2)
        tracker.close()

    def test_a_change_in_the_picture_is_searched_on_that_frame(self):
        backend = _EmptyRoomBackend()
        tracker = _tracker(backend)
        clock = _Clock()
        frame = np.full((480, 640, 3), 90, np.uint8)
        with mock.patch("skalitz.engine.tracker.time.perf_counter", clock):
            self._run(tracker, frame, clock, tracker.IDLE_AFTER_S + 1.0)
            self.assertTrue(tracker.idle_active)
            clock.t += 0.01   # well inside the 0.25 s idle interval
            walk_in = frame.copy()
            walk_in[100:400, 40:140] = 220   # someone walks in at the side
            backend.dancer = True
            before = backend.calls
            out = tracker.process_frame_multi(walk_in, capture_ts=clock.t)
        self.assertEqual(backend.calls, before + 1, "the changed frame must be searched at once")
        self.assertTrue(out.any_tracked)
        tracker.close()

    def test_a_dancer_in_view_never_idles_and_the_setting_turns_it_off(self):
        backend = _EmptyRoomBackend()
        backend.dancer = True
        tracker = _tracker(backend)
        clock = _Clock()
        frame = np.full((480, 640, 3), 90, np.uint8)
        with mock.patch("skalitz.engine.tracker.time.perf_counter", clock):
            self._run(tracker, frame, clock, tracker.IDLE_AFTER_S + 2.0)
        self.assertFalse(tracker.idle_active)
        self.assertGreaterEqual(backend.calls, int((tracker.IDLE_AFTER_S + 2.0) * 60) - 2)
        tracker.close()

        backend = _EmptyRoomBackend()
        tracker = _tracker(backend, idle_mode_enabled=False)
        clock = _Clock()
        with mock.patch("skalitz.engine.tracker.time.perf_counter", clock):
            self._run(tracker, frame, clock, tracker.IDLE_AFTER_S + 2.0)
        self.assertFalse(tracker.idle_active)
        self.assertGreaterEqual(backend.calls, int((tracker.IDLE_AFTER_S + 2.0) * 60) - 2)
        tracker.close()


class TestFairCropSchedule(unittest.TestCase):
    def _scheduler(self, n, centers, width):
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = n
        tr.cfg = {}
        tr.backend = SimpleNamespace(detect_video_crops=lambda *a, **k: [])
        tr._parallel_2p_miss_cooldown = 0
        tr._slot_stage_rois = [None] * 4
        tr._slot_roi_oversize = [0] * 4
        tr._slot_crop_credit = [0.0] * 4
        tr.frame_index = 1
        tr.slots = []
        for cx in centers:
            lms = [SimpleNamespace(x=cx, y=0.5, visibility=0.95, presence=0.95) for _ in range(33)]
            tr.slots.append(SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=lms))
        half = width / 2.0

        def box(norm_lm, prev_box, oversize, **_kw):
            cx = float(norm_lm[0].x)
            return (cx - half, 0.2, cx + half, 1.0), 0
        tr._compute_hysteresis_stage_box = box
        return tr

    def _shares(self, tr, frames=300):
        got = Counter(); gaps = Counter(); last = {}
        for f in range(frames):
            tr.frame_index = f + 1
            plan = tr._compute_checkerboard_crops()
            self.assertIsNotNone(plan)
            infer, boxes, hold = plan
            self.assertEqual(len(infer), 2)
            self.assertEqual(sorted(infer + hold), list(range(tr.max_players)))
            for s in infer:
                got[s] += 1
                gaps[s] = max(gaps[s], f - last.get(s, -1))
                last[s] = f
        return got, gaps

    def test_three_players_standing_close_get_the_same_share(self):
        # P1 and P2 crops overlap (IoU ~0.3): the old fixed pairs sent that pair to the full-picture search
        tr = self._scheduler(3, [0.25, 0.47, 0.83], width=0.37)
        got, gaps = self._shares(tr)
        self.assertEqual(set(got.values()), {200}, got)
        self.assertLessEqual(max(gaps.values()), 2)

    def test_four_players_get_the_same_share(self):
        tr = self._scheduler(4, [0.125, 0.375, 0.625, 0.875], width=0.29)
        got, gaps = self._shares(tr)
        self.assertEqual(set(got.values()), {150}, got)
        self.assertLessEqual(max(gaps.values()), 2)

    def test_a_crossover_takes_the_full_picture_search(self):
        tr = self._scheduler(3, [0.40, 0.45, 0.83], width=0.37)   # P1 and P2 nearly on top of each other
        self.assertIsNone(tr._compute_checkerboard_crops())


if __name__ == "__main__":
    unittest.main()
