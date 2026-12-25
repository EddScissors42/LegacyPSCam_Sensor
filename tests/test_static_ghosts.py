"""
Still ghosts: an object the network reads as a person standing still. 2026-12-25 17:43: while the dancer stood
still, the probe confirmed such a pose as a second dancer, switched the song to the 2P path (13-22 frames/s for
5 s) and the real player's slot was lost. A pose that was tracked, never moved, never joined the game and was
lost marks its place; the probe then ignores a still pose there, but not a person moving there.
"""
import math
import time
import unittest
from types import SimpleNamespace

from skalitz.engine.player_slot import PlayerFrame
from skalitz.engine.tracker import SkalitzTracker

FPS = 30.0


def _pose(cx, t=0.0, dancing=False, sh_w=0.10):
    lm = [SimpleNamespace(x=cx, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    lm[11] = SimpleNamespace(x=cx - sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    lm[12] = SimpleNamespace(x=cx + sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    for k in (0, 23, 24, 27, 28):   # head and legs: a person-sized pose
        lm[k] = SimpleNamespace(x=cx, y=0.20 if k == 0 else 0.90, z=0.0, visibility=0.95, presence=0.95)
    swing = 0.12 * math.sin(2 * math.pi * 1.5 * t) if dancing else 0.0
    lm[15] = SimpleNamespace(x=cx - sh_w + swing, y=0.55 - swing, z=0.0, visibility=0.95, presence=0.95)
    lm[16] = SimpleNamespace(x=cx + sh_w - swing, y=0.55 + swing, z=0.0, visibility=0.95, presence=0.95)
    return lm


class TestStaticGhosts(unittest.TestCase):
    def setUp(self):
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = 4
        tr.cfg = {}
        tr._admission = [SkalitzTracker._new_admission() for _ in range(4)]
        tr.slots = [SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None) for _ in range(4)]
        self.tr = tr
        self.t0 = time.perf_counter() - 20.0
        self.t = 0.0

    def _run(self, seconds, people):
        """people: {slot: (cx, dancing)}; admission runs on perf_counter-based times like the real loop."""
        for _ in range(int(seconds * FPS)):
            self.t += 1.0 / FPS
            out = [None] * 4
            for i, slot in enumerate(self.tr.slots):
                if i in people:
                    cx, dancing = people[i]
                    lms = _pose(cx, self.t, dancing)
                    slot.is_currently_tracked, slot.last_norm_landmarks = True, lms
                    out[i] = PlayerFrame(slot_index=i, tracked=True, kinect_joints=[(0, 0, 0, 1)] * 25,
                                         norm_landmarks=lms, center_z=2.0)
                else:
                    slot.is_currently_tracked, slot.last_norm_landmarks = False, None
            self.tr._admit_for_game(self.tr.slots, out, self.t0 + self.t, stereo=False)

    def _ghost_seen_once(self):
        self._run(1.0, {0: (0.30, True)})
        self._run(4.0, {0: (0.30, True), 1: (0.85, False)})   # the ghost is tracked, never moves
        self._run(0.5, {0: (0.30, True)})                     # and is lost
        self.assertEqual(len(self.tr._static_ghosts), 1)

    def test_the_probe_ignores_a_still_pose_where_a_ghost_was(self):
        self._ghost_seen_once()
        probe = [SimpleNamespace(norm_landmarks=_pose(0.85))]
        for _ in range(4):
            self.assertEqual(self.tr._probe_newcomers(probe), [])

    def test_a_person_moving_there_still_counts(self):
        self._ghost_seen_once()
        self.assertEqual(self.tr._probe_newcomers([SimpleNamespace(norm_landmarks=_pose(0.85, 0.0, True))]), [])
        mover = SimpleNamespace(norm_landmarks=_pose(0.85, 1 / 6, True))   # wrists moved since the last probe
        self.assertEqual(self.tr._probe_newcomers([mover]), [mover])

    def test_a_still_pose_elsewhere_still_counts(self):
        self._ghost_seen_once()
        other = SimpleNamespace(norm_landmarks=_pose(0.60))
        self.assertEqual(self.tr._probe_newcomers([other]), [other])

    def test_someone_who_danced_or_played_leaves_no_ghost(self):
        self._run(1.0, {0: (0.30, True)})
        self._run(4.0, {0: (0.30, True), 1: (0.85, True)})
        self._run(0.5, {0: (0.30, True)})
        self.assertEqual(getattr(self.tr, "_static_ghosts", []), [])


if __name__ == "__main__":
    unittest.main()
