"""Idle mode (empty, still room), the fair 3P/4P crop scheduler and the elastic 4P join rules."""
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

    def test_checkerboard_resumes_after_a_lane_reset_with_the_arms_out(self):
        # Real stage boxes (no stub): after a lane reset they are rebuilt from the landmarks; built with the
        # arms out they overlap past CB_CROSSOVER_IOU, and the hysteresis must not keep them frozen once the
        # arms come back in (the body still inside them), or 4P stays on the full picture for good
        centers = [0.20, 0.40, 0.60, 0.80]
        tr = self._scheduler(4, centers, width=0.0)
        del tr._compute_hysteresis_stage_box

        def pose(cx, arm):
            lms = [SimpleNamespace(x=cx + (0.04 if i % 2 else -0.04), y=0.30 + 0.6 * i / 32,
                                   visibility=0.95, presence=0.95) for i in range(33)]
            for i in (13, 15, 17, 19, 21):
                lms[i] = SimpleNamespace(x=cx + arm, y=0.40, visibility=0.95, presence=0.95)
            for i in (14, 16, 18, 20, 22):
                lms[i] = SimpleNamespace(x=cx - arm, y=0.40, visibility=0.95, presence=0.95)
            return lms

        def set_arms(arm):
            for sl, cx in zip(tr.slots, centers, strict=True):
                sl.last_norm_landmarks = pose(cx, arm)

        set_arms(0.04)
        self.assertIsNotNone(tr._compute_checkerboard_crops(), "arms in: checkerboard")
        tr._reset_crop_lanes()
        set_arms(0.14)
        for f in range(8):   # 4 cooldown frames, then arms-out boxes that cross over
            tr.frame_index += 1
            self.assertIsNone(tr._compute_checkerboard_crops(), f"frame {f}: full picture")
        set_arms(0.04)
        for f in range(10):
            tr.frame_index += 1
            self.assertIsNotNone(tr._compute_checkerboard_crops(), f"arms back in, frame {f}: checkerboard again")

    def test_a_box_holding_a_neighbours_shoulders_is_a_crossover(self):
        # Each crop's pose goes straight to its slot: P1's wide box (IoU with P2's well under 0.45) reaches
        # over P2's shoulders, so it could hand P1 the pose of P2
        tr = self._scheduler(3, [0.20, 0.45, 0.80], width=0.0)
        boxes = {0.20: (0.00, 0.2, 0.50, 1.0), 0.45: (0.32, 0.2, 0.58, 1.0), 0.80: (0.66, 0.2, 0.94, 1.0)}
        tr._compute_hysteresis_stage_box = lambda norm_lm, prev, ov, **_kw: (boxes[float(norm_lm[0].x)], 0)
        tr._slot_stage_rois = [boxes[0.20], boxes[0.45], boxes[0.80], None]
        self.assertIsNone(tr._compute_checkerboard_crops())
        self.assertEqual(tr._slot_stage_rois[:3], [None, None, boxes[0.80]], "the crossing pair starts over")

        boxes[0.20] = (0.00, 0.2, 0.34, 1.0)   # arms back in
        self.assertIsNotNone(tr._compute_checkerboard_crops())



def _pose_at(cx, sh_w=0.10):
    lm = [SimpleNamespace(x=cx, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    lm[11] = SimpleNamespace(x=cx - sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    lm[12] = SimpleNamespace(x=cx + sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    return lm


class TestElastic4P(unittest.TestCase):
    def _bare(self, tracked_x):
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = 4
        tr.slots = []
        for cx in tracked_x + [None] * (4 - len(tracked_x)):
            tr.slots.append(SimpleNamespace(
                is_currently_tracked=cx is not None,
                last_norm_landmarks=_pose_at(cx) if cx is not None else None,
            ))
        return tr

    def test_a_pose_on_a_tracked_dancer_does_not_open_a_new_slot(self):
        tr = self._bare([0.20, 0.80])
        dets = [(None, _pose_at(0.21), None), (None, _pose_at(0.50), None)]
        # The associator gave the pose standing on P1 to the empty slot 2, P1 got nothing
        out = tr._keep_newcomers_off_tracked(tr.slots, {2: 0, 3: 1}, dets)
        self.assertEqual(out.get(0), 0, out)
        self.assertNotIn(2, out)
        self.assertEqual(out.get(3), 1, "a real newcomer apart from everyone keeps its new slot")

    def test_the_probe_seed_joins_the_candidates_unless_someone_stands_there(self):
        tr = self._bare([0.20, 0.80])
        seed = RawPoseDetection(world_landmarks=None, norm_landmarks=_pose_at(0.50), segmentation_mask=None)
        tr._squad_seed, tr._squad_seed_frames = [seed], 2
        got = tr._take_squad_seed([RawPoseDetection(None, _pose_at(0.20), None)])
        self.assertEqual(len(got), 2)
        got = tr._take_squad_seed([RawPoseDetection(None, _pose_at(0.52), None)])
        self.assertEqual(len(got), 1, "a detection already there is not doubled")
        self.assertEqual(tr._squad_seed_frames, 0)
        self.assertEqual(len(tr._take_squad_seed([])), 0, "the seed is used for a few frames only")

    def test_ps_camera_tracks_up_to_four_and_the_webcam_follows_its_setting(self):
        from sensor.config_manager import players_for_camera_mode

        self.assertEqual(players_for_camera_mode("pscam"), 4)
        self.assertEqual(players_for_camera_mode("webcam", {"webcam_players": 2}), 2)
        self.assertEqual(players_for_camera_mode("phone_cam", {"webcam_players": 2}), 1)


if __name__ == "__main__":
    unittest.main()
