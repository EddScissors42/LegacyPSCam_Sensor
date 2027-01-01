"""
Regression tests for SkalitzTracker bookkeeping bugs:
  1. 2P with both dancers in view drops a finished second-player probe instead of keeping it, so its
     (old) detection is not read once a dancer leaves.
  2. 3P/4P counts the crop-miss cooldown down once per frame, not twice.
  3. get_turbo_stats() counts the 3P/4P checkerboard frames.
And a guard: recalibrate() ([C]) mid-song keeps every player in the game and in their game slot.
"""
from __future__ import annotations

from concurrent.futures import Future
from types import SimpleNamespace
import time
import unittest
from unittest import mock

import numpy as np

from skalitz.engine.tracker import LEFT_SHOULDER, RIGHT_SHOULDER, SkalitzTracker
from tests import test_refactor_characterization as golden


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

    def test_the_drop_also_clears_the_probe_streak(self):
        tr = self.tracker
        stale: Future = Future()
        stale.set_result([_dancer(0.70)])
        tr._solo_probe_future = stale
        tr._probe_streak = 1   # an earlier probe hit waits for its confirmation
        for i, cx in enumerate((0.30, 0.70)):
            tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
            tr.slots[i]._dt_since_detection = 0.0
        self.assertFalse(tr._solo_2p_relay_allowed())
        self.assertEqual(tr._probe_streak, 0, "the hit from before both were tracked goes with the probe")

        # P2 leaves, then a single probe hit arrives (an object or edge pose): one hit alone must not confirm
        tr.slots[1].reset(reset_identity=True)
        tr._duo_hold_until = 0.0
        one: Future = Future()
        one.set_result([_dancer(0.90)])
        tr._solo_probe_future = one
        self.assertTrue(tr._solo_2p_relay_allowed())
        self.assertEqual(tr._probe_streak, 1)
        self.assertEqual(tr._path_counts["probe_hits"], 0)
        self.assertEqual(tr._squad_seed, [])
        self.assertEqual(tr._squad_seed_frames, 0)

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
            tr._probe_streak, tr._probe_hit_ts = 1, time.perf_counter()
            for i, cx in enumerate((0.20, 0.50)):
                tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
                tr.slots[i]._dt_since_detection = 0.0
            self.assertFalse(tr._solo_2p_relay_allowed())
            self.assertIsNone(tr._solo_probe_future)
            self.assertEqual(tr._path_counts["probe_hits"], 1, "3P: the probe looks for a third dancer")
            self.assertEqual(tr._squad_seed_frames, tr.SQUAD_SEED_FRAMES)
        finally:
            tr.close()


class _CropBackend:
    """Crop-capable backend: every crop finds its dancer; counts full-picture searches and crop calls."""

    name = "mock_crops"
    supports_bgr_crops = True
    relay_worker_count = 2

    def __init__(self) -> None:
        self.full_calls = 0
        self.crop_calls = 0

    def detect_video(self, image_rgb, timestamp_ms):
        self.full_calls += 1
        return []

    def detect_video_crops(self, image, timestamp_ms, boxes, max_crop_w=256, src_is_bgr=False, slot_indices=None):
        self.crop_calls += 1
        return [(_dancer(0.5), box) for box in boxes]

    def close(self) -> None:
        pass


class TestCropMissCooldown(unittest.TestCase):
    CENTERS = (0.17, 0.50, 0.83)

    def _tracker(self, max_players: int):
        backend = _CropBackend()
        tr = SkalitzTracker(max_players=max_players, backend=backend, cfg={"_target_fps": 60.0})
        for i, cx in enumerate(self.CENTERS):
            tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
            tr.slots[i]._dt_since_detection = 0.0
        return tr, backend

    def _full_frames_before_crops(self, tr, backend, frames: int = 8) -> list:
        """Runs `frames` frames (detections not applied, so the dancers stay put); True = full picture."""
        frame = np.zeros((240, 320, 3), np.uint8)
        path = []
        with mock.patch.object(SkalitzTracker, "_finalize_detections", lambda self, **kw: None):
            for _ in range(frames):
                n_full = backend.full_calls
                tr.process_frame_multi(frame)
                path.append(backend.full_calls > n_full)
        return path

    def test_3p_squad_takes_the_full_picture_for_the_next_4_frames(self):
        tr, backend = self._tracker(max_players=3)
        try:
            self.assertEqual(self._full_frames_before_crops(tr, backend, frames=2), [False, False])
            tr._reset_crop_lanes()   # a missed crop
            path = self._full_frames_before_crops(tr, backend)
            self.assertEqual(path, [True] * 4 + [False] * 4, "4 full-picture frames, then the crops again")
            self.assertEqual(tr._parallel_2p_miss_cooldown, 0)
        finally:
            tr.close()

    def test_2p_still_takes_4_full_picture_frames(self):
        tr, backend = self._tracker(max_players=2)
        try:
            tr._reset_crop_lanes()
            path = self._full_frames_before_crops(tr, backend, frames=6)
            self.assertEqual(path, [True] * 4 + [False] * 2)
        finally:
            tr.close()

    def test_3p_parallel_2p_alone_still_counts_down(self):
        # With the checkerboard off, the 2P crop path is the one that counts the cooldown down
        backend = _CropBackend()
        tr = SkalitzTracker(max_players=3, backend=backend, cfg={"_target_fps": 60.0, "checkerboard_4p_enabled": False})
        try:
            for i, cx in enumerate((0.25, 0.75)):
                tr.slots[i].last_norm_landmarks = _dancer(cx).norm_landmarks
                tr.slots[i]._dt_since_detection = 0.0
            tr._reset_crop_lanes()
            path = self._full_frames_before_crops(tr, backend, frames=6)
            self.assertEqual(path, [True] * 4 + [False] * 2)
        finally:
            tr.close()


class TestTurboStats(unittest.TestCase):
    def test_checkerboard_frames_are_counted(self):
        tr = SkalitzTracker(max_players=4, backend=_ProbeBackend(), cfg={"_target_fps": 60.0})
        try:
            tr.frames_checkerboard_4p = 6
            tr.frames_parallel_2p = 2
            tr.frames_fullframe = 2
            tr.frames_relay_1p = 1
            stats = tr.get_turbo_stats()
            self.assertEqual(stats["frames_checkerboard_4p"], 6)
            self.assertEqual(stats["parallel_2p_pct"], 20.0, "2 of the 10 searched frames")
            self.assertEqual(stats["relay_1p_pct"], 10.0)
            self.assertEqual(stats["checkerboard_4p_pct"], 60.0)
        finally:
            tr.close()

    def test_1p_2p_ratios_unchanged(self):
        tr = SkalitzTracker(max_players=2, backend=_ProbeBackend(), cfg={"_target_fps": 60.0})
        try:
            tr.frames_parallel_2p, tr.frames_fullframe, tr.frames_relay_1p = 3, 1, 1
            stats = tr.get_turbo_stats()
            self.assertEqual((stats["parallel_2p_pct"], stats["relay_1p_pct"]), (75.0, 25.0))
            self.assertEqual(stats["frames_checkerboard_4p"], 0)
        finally:
            tr.close()


class TestRecalibrateKeepsTheGame(golden._CharacterizationBase):
    """
    recalibrate() resets every engine slot and ends each admission record at once (an in-game player leaves a
    handover ghost carrying their game slot), so each dancer found again where they stood keeps playing in
    the same game slot, and the game hold covers the frames in between. Clearing the records would drop P2+
    until they dance in again; leaving them to the next frame lets that frame (which may find every dancer
    again, in other engine slots) carry each record on with someone else, swapping players between game
    slots (bodies) mid-song.
    """

    def _step(self, tr, backend, people, f):
        t = f / golden.FPS
        self.clock.now = 1000.0 + t
        backend.people, backend.t = people, t
        return tr.process_frame_multi(golden._draw_frame(people, t), capture_ts=self.clock.now - 0.012)

    @staticmethod
    def _dancer_x_by_game_slot(tr):
        out = {}
        for e, g in tr._game_slot_of.items():
            lms = tr.slots[e].last_norm_landmarks
            out[g] = round(0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x)), 2)
        return out

    def _recalibrate_mid_song(self, script):
        backend = golden._ScriptedBackend(supports_bgr_crops=True)
        tr = self._make(3, backend)
        people = script[-1]
        f = 0
        for f, now_in_view in enumerate(script):
            res = self._step(tr, backend, now_in_view, f)
        self.assertEqual(res.tracked_mask, 0b111, "all three dancers in the game before [C]")
        before = self._dancer_x_by_game_slot(tr)
        self.assertEqual(len(before), 3)
        return tr, backend, people, f, before

    def test_three_players_keep_their_game_slots_through_a_recalibration(self):
        people = [golden._Dancer(0.18, swing=0.06), golden._Dancer(0.50, swing=0.07), golden._Dancer(0.82, swing=0.08)]
        tr, backend, people, f, before = self._recalibrate_mid_song([people] * 250)

        tr.recalibrate()
        self.assertFalse(any(s.is_currently_tracked for s in tr.slots), "every engine slot starts over")
        masks = [self._step(tr, backend, people, f + 1 + k).tracked_mask for k in range(60)]
        self.assertEqual(set(masks), {0b111}, "no player leaves the game")
        self.assertEqual(self._dancer_x_by_game_slot(tr), before, "each dancer keeps their game slot")

    def test_game_slots_hold_when_the_engine_slots_were_not_left_to_right(self):
        # The rightmost dancer comes in first, so engine slot 0 follows them; after [C] the next frame
        # finds all three again, left to right, in other engine slots
        a, b, c = golden._Dancer(0.82, swing=0.08), golden._Dancer(0.50, swing=0.08), golden._Dancer(0.18, swing=0.08)
        tr, backend, people, f, before = self._recalibrate_mid_song([[a]] * 60 + [[a, b, c]] * 250)
        engine_x = [round(float(s.last_norm_landmarks[LEFT_SHOULDER].x), 1) for s in tr.slots[:3]]
        self.assertNotEqual(engine_x, sorted(engine_x), "the scene must start with the engine slots out of order")

        tr.recalibrate()
        masks = [self._step(tr, backend, people, f + 1 + k).tracked_mask for k in range(60)]
        self.assertEqual(set(masks), {0b111}, "no player leaves the game")
        self.assertEqual(self._dancer_x_by_game_slot(tr), before, "each dancer keeps their game slot")


if __name__ == "__main__":
    unittest.main()
