"""Game slots, duplicate slots and the zoomed-out relay for a dancer too close to the camera."""
import unittest
from types import SimpleNamespace

import numpy as np

from skalitz.engine.player_slot import PlayerFrame
from skalitz.engine.tracker import SkalitzTracker
from tests.test_game_admission import FPS, _pose


def _tracker():
    tr = SkalitzTracker.__new__(SkalitzTracker)
    tr.max_players = 4
    tr.cfg = {}
    tr._admission = [SkalitzTracker._new_admission() for _ in range(4)]
    tr.slots = [SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None) for _ in range(4)]
    return tr


def _frame(i, lms, coasting=False):
    return PlayerFrame(slot_index=i, tracked=True, coasting=coasting, kinect_joints=[(0, 0, 0, 1)] * 25,
                       norm_landmarks=lms, center_z=2.0)


class TestGameSlots(unittest.TestCase):
    def setUp(self):
        self.tr = _tracker()
        self.t = 0.0

    def _run(self, seconds, people):
        """people: {engine slot: x}; every one dances. Returns {game slot: engine slot's x} on the last frame."""
        game = {}
        for _ in range(max(1, int(seconds * FPS))):
            self.t += 1.0 / FPS
            out = [None] * 4
            for i, slot in enumerate(self.tr.slots):
                if i in people:
                    lms = _pose(people[i], self.t, True)
                    slot.is_currently_tracked, slot.last_norm_landmarks = True, lms
                    out[i] = _frame(i, lms)
                else:
                    slot.is_currently_tracked, slot.last_norm_landmarks = False, None
            now = 1000.0 + self.t
            res = self.tr._admit_for_game(self.tr.slots, out, now, stereo=False)
            res, _g2e = self.tr._to_game_slots(self.tr.slots, res, now)
            game = {g: round(float(pf.norm_landmarks[11].x + pf.norm_landmarks[12].x) / 2, 2)
                    for g, pf in enumerate(res) if pf is not None and pf.tracked}
            for g, pf in enumerate(res):
                if pf is not None:
                    self.assertEqual(pf.slot_index, g)
        return game

    def test_a_lone_player_in_engine_slot_2_is_p1_in_the_game(self):
        self.assertEqual(self._run(0.5, {1: 0.4}), {0: 0.4})

    def test_a_player_moved_to_another_engine_slot_keeps_their_game_slot(self):
        self._run(2.0, {1: 0.4})
        self._run(0.1, {})          # lost for a moment...
        self.assertEqual(self._run(0.3, {0: 0.41}), {0: 0.41}, "...found in engine slot 1: still P1")

    def test_two_players_keep_their_game_slots_when_one_moves_slot(self):
        self._run(2.0, {0: 0.3})
        self._run(4.0, {0: 0.3, 2: 0.7})
        self.assertEqual(self._run(0.1, {0: 0.3, 2: 0.7}), {0: 0.3, 1: 0.7})
        self._run(0.1, {0: 0.3})
        self.assertEqual(self._run(0.3, {0: 0.3, 3: 0.71}), {0: 0.3, 1: 0.71})

    def test_a_lost_player_is_held_briefly_then_released(self):
        self._run(1.0, {0: 0.4})
        self.assertEqual(self._run(0.3, {}), {0: 0.4}, "held frozen for a short loss")
        self.assertEqual(self._run(1.0, {}), {})


class TestDuplicateSlots(unittest.TestCase):
    def test_the_frozen_copy_of_a_dancer_is_released(self):
        tr = _tracker()
        tr.slots = [SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=_pose(x, 0, False),
                                    reset=lambda **_k: None) for x in (0.40, 0.41, 0.80, 0.0)]
        tr.slots[3].is_currently_tracked = False
        released = []

        def _reset(i):
            released.append(i)
            tr.slots[i].is_currently_tracked = False

        for i, sl in enumerate(tr.slots):
            sl.reset = (lambda i=i, **_k: _reset(i))
        out = [_frame(0, None, coasting=True), _frame(1, None), _frame(2, None), None]
        for k in range(12):
            res = tr._release_duplicate_slots(tr.slots, out, 10.0 + k / FPS)
            out = [r if tr.slots[i].is_currently_tracked else None for i, r in enumerate(res)]
        self.assertEqual(released, [0], "the coasting pose on the dancer goes, the live one stays")
        self.assertIsNone(res[0])
        self.assertIsNotNone(res[2], "a dancer standing apart is never touched")

    def test_a_released_player_hands_their_place_and_game_slot_to_the_live_copy(self):
        tr = _tracker()
        tr.slots = [SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=_pose(x, 0, False))
                    for x in (0.40, 0.0, 0.41, 0.0)]
        tr.slots[1].is_currently_tracked = tr.slots[3].is_currently_tracked = False

        def _reset(i):
            tr.slots[i].is_currently_tracked = False
            tr.slots[i].last_norm_landmarks = None

        for i, sl in enumerate(tr.slots):
            sl.reset = (lambda i=i, **_k: _reset(i))
        tr._admission[0].update(in_game=True, since=1.0, last_active=9.0)
        tr._game_slot_of = {0: 0}
        out = [_frame(0, None, coasting=True), None, _frame(2, None), None]
        for k in range(12):
            res = tr._release_duplicate_slots(tr.slots, out, 10.0 + k / FPS)
            out = [r if tr.slots[i].is_currently_tracked else None for i, r in enumerate(res)]
        self.assertTrue(tr._admission[2]["in_game"], "the live copy is in the game at once")
        self.assertEqual(tr._game_slot_of, {2: 0}, "and keeps the player's game slot")
        game, _g2e = tr._to_game_slots(tr.slots, out, 10.5)
        self.assertIsNotNone(game[0])
        self.assertFalse(game[0].coasting, "the game gets the live pose, not a frozen one")

    def test_a_brief_overlap_releases_nothing(self):
        tr = _tracker()
        tr.slots = [SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=_pose(x, 0, False),
                                    reset=lambda **_k: None) for x in (0.40, 0.41)]
        out = [_frame(0, None), _frame(1, None)]
        for k in range(5):
            res = tr._release_duplicate_slots(tr.slots, out, 10.0 + k / FPS)
        self.assertTrue(all(r is not None for r in res))


class TestCloseDancerPadding(unittest.TestCase):
    def _tracker_with_height(self, h):
        tr = _tracker()
        tr.cfg = {"close_dancer_padding": True}
        tr._close_pad_on, tr._close_pad_streak, tr._close_pad_lost_at = False, 0, None
        lms = [SimpleNamespace(x=0.5, y=0.5 + h * (k / 32.0 - 0.5)) for k in range(33)]
        tr.slots[0].is_currently_tracked, tr.slots[0].last_norm_landmarks = True, lms
        return tr

    def test_turns_on_for_a_dancer_filling_the_picture_and_off_when_they_step_back(self):
        tr = self._tracker_with_height(1.25)
        boxes = [tr._close_pad_box(float(k)) for k in range(4)]
        self.assertIsNone(boxes[0])
        self.assertEqual(boxes[-1], (-0.25, -0.25, 1.25, 1.25))
        tr.slots[0].last_norm_landmarks = self._tracker_with_height(0.8).slots[0].last_norm_landmarks
        self.assertIsNone(tr._close_pad_box(5.0))

    def test_stays_on_briefly_after_the_close_dancer_is_lost(self):
        tr = self._tracker_with_height(1.25)
        for k in range(4):
            tr._close_pad_box(float(k))
        tr.slots[0].is_currently_tracked = False
        self.assertIsNotNone(tr._close_pad_box(10.0))
        self.assertIsNotNone(tr._close_pad_box(11.0))
        self.assertIsNone(tr._close_pad_box(12.0))

    def test_off_unless_turned_on(self):
        tr = self._tracker_with_height(1.25)
        tr.cfg = {}
        self.assertTrue(all(tr._close_pad_box(float(k)) is None for k in range(5)))

    def test_a_point_in_the_bordered_picture_maps_back_to_the_frame(self):
        tr = _tracker()
        buf = np.zeros((130, 200, 3), np.uint8)
        buf[20:40, 30:50] = 255     # bright patch in frame coordinates
        tr._pad_into_border(buf)
        ys, xs = np.nonzero(buf[:, :, 0] > 200)
        box = (-0.25, -0.25, 1.25, 1.25)
        lm = SimpleNamespace(x=(xs.mean() + 0.5) / 200, y=(ys.mean() + 0.5) / 130, z=0.0)
        tr.segmentation_mode = "geometric"
        (back,), _seg = tr._remap_crop_detection([lm], None, box)
        self.assertAlmostEqual(back.x, 40 / 200, delta=0.01)
        self.assertAlmostEqual(back.y, 30 / 130, delta=0.01)
        self.assertEqual(int(buf[0, 0, 0]), 114, "the border is grey")


if __name__ == "__main__":
    unittest.main()
