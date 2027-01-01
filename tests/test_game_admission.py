"""Game admission (2P-4P): watchers, people filming and people walking past never become players."""
import math
import random
import unittest
from types import SimpleNamespace

from skalitz.engine.player_slot import PlayerFrame
from skalitz.engine.tracker import SkalitzTracker

FPS = 30.0


def _pose(cx, t, dancing, sh_w=0.10, stepping=False, hz=1.5):
    """Shoulders at `cx`; wrists swing around the shoulders `hz` times a second when `dancing`, hang still
    otherwise; with `stepping` the feet step side to side (arms down)."""
    lm = [SimpleNamespace(x=cx, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    lm[11] = SimpleNamespace(x=cx - sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    lm[12] = SimpleNamespace(x=cx + sh_w / 2, y=0.35, z=0.0, visibility=0.95, presence=0.95)
    swing = 0.12 * math.sin(2 * math.pi * hz * t) if dancing else 0.0
    lm[15] = SimpleNamespace(x=cx - sh_w + swing, y=0.30 - swing, z=0.0, visibility=0.95, presence=0.95)
    lm[16] = SimpleNamespace(x=cx + sh_w - swing, y=0.30 + swing, z=0.0, visibility=0.95, presence=0.95)
    if stepping:
        step = 0.06 * math.sin(2 * math.pi * 1.0 * t)
        lm[27] = SimpleNamespace(x=cx - sh_w / 2 + step, y=0.85 - abs(step) * .3, z=0.0, visibility=0.95, presence=0.95)
        lm[28] = SimpleNamespace(x=cx + sh_w / 2 + step, y=0.85, z=0.0, visibility=0.95, presence=0.95)
    return lm


class TestGameAdmission(unittest.TestCase):
    def setUp(self):
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = 4
        tr.cfg = {}
        tr._admission = [SkalitzTracker._new_admission() for _ in range(4)]
        tr.slots = [SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None) for _ in range(4)]
        self.tr = tr
        self.t = 0.0
        self.hz, self.fps = 1.5, FPS
        self.pose = lambda i, lms: lms      # a test may reshape the pose of slot i

    def _run(self, seconds, people, stereo=False):
        """people: {slot: (cx_at(t), dancing_at(t), z)}; returns the in-game slots seen on the last frame."""
        in_game = set()
        for _ in range(int(seconds * self.fps)):
            self.t += 1.0 / self.fps
            out = [None] * 4
            for i, slot in enumerate(self.tr.slots):
                if i in people:
                    cx_f, dance_f, z = people[i][:3]
                    steps = len(people[i]) > 3 and people[i][3](self.t)
                    if len(people[i]) > 4 and people[i][4](self.t):    # not seen this frame (coasting)
                        slot.is_currently_tracked, slot.last_norm_landmarks = True, None
                        out[i] = PlayerFrame(slot_index=i, tracked=True, kinect_joints=[(0, 0, 0, 1)] * 25,
                                             norm_landmarks=None, center_z=z, coasting=True)
                        continue
                    lms = self.pose(i, _pose(cx_f(self.t), self.t, dance_f(self.t), stepping=steps, hz=self.hz))
                    slot.is_currently_tracked, slot.last_norm_landmarks = True, lms
                    out[i] = PlayerFrame(slot_index=i, tracked=True, kinect_joints=[(0, 0, 0, 1)] * 25,
                                         norm_landmarks=lms, center_z=z)
                else:
                    slot.is_currently_tracked, slot.last_norm_landmarks = False, None
            res = self.tr._admit_for_game(self.tr.slots, out, 1000.0 + self.t, stereo=stereo)
            in_game = {i for i, pf in enumerate(res) if pf is not None and pf.tracked}
        return in_game

    @staticmethod
    def _still(x):
        return (lambda t: x)

    def test_first_dancer_plays_at_once_and_a_watcher_never_joins(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self.assertEqual(self._run(0.1, {0: p1}), {0})
        watcher = (self._still(0.75), lambda t: False, 2.3)
        self.assertEqual(self._run(10.0, {0: p1, 1: watcher}), {0})

    def test_a_second_dancer_joins_after_dancing_in_place(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        p2 = (self._still(0.75), lambda t: True, 2.2)
        self.assertEqual(self._run(1.0, {0: p1, 1: p2}), {0}, "not before ADMIT_MIN_S")
        self.assertEqual(self._run(2.0, {0: p1, 1: p2}), {0, 1})

    def test_moves_that_end_where_they_began_count(self):
        # An arm up and down once per activity sample: both ends of every sample look the same
        for hz in (1.0 / SkalitzTracker.ACTIVITY_SAMPLE_S, 1.25, 2.0, 3.0):
            with self.subTest(hz=hz):
                self.setUp()
                self.hz = hz
                p1, p2 = (self._still(0.3), lambda t: True, 2.0), (self._still(0.75), lambda t: True, 2.2)
                self._run(1.0, {0: p1})
                self.assertEqual(self._run(3.0, {0: p1, 1: p2}), {0, 1})

    def test_steps_with_the_arms_down_count_too(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        self.assertEqual(self._run(4.0, {0: p1, 1: (self._still(0.75), lambda t: False, 2.2, lambda t: True)}), {0, 1})

    def test_still_feet_do_not_move_when_an_arm_goes_up(self):
        # The body measures taller with the arm up, so feet measured with that height frame by frame seemed to move
        def arm_hardly_seen(i, lms):
            if i == 1:
                lms[27].y = lms[28].y = 0.85
                lms[15].visibility = lms[16].visibility = 0.3
                lms[15].y = 0.05 + 0.25 * (math.sin(2 * math.pi * self.t) > 0)
            return lms
        self.pose = arm_hardly_seen
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        self.assertEqual(self._run(10.0, {0: p1, 1: (self._still(0.75), lambda t: False, 2.2)}), {0})
        self.assertEqual(sum(s for _, s in self.tr._admission[1]["legs"]), 0.0)

    def test_someone_who_walked_in_joins_once_they_dance_on_the_spot(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        t0 = self.t
        comes = (lambda t: max(0.72, 0.98 - 0.13 * (t - t0)), lambda t: True, 2.2)    # 2 s of walking, arms swinging
        self.assertEqual(self._run(2.2, {0: p1, 1: comes}), {0}, "walking in does not count as dancing")
        self.assertEqual(self._run(4.0, {0: p1, 1: comes}), {0, 1})

    def test_someone_walking_towards_the_camera_does_not_join_on_the_way(self):
        t0 = 1.0

        def nearer(i, lms):
            slot = self.tr.slots[i]
            k = 1.0 if i == 0 else 1.8 / (4.0 - 1.3 * min(1.7, self.t - t0))     # from 4 m to 1.8 m, at a walk
            slot.last_world_landmarks = [SimpleNamespace(x=q.x * 2, y=q.y * 2, z=0.0) for q in lms]
            if i == 1:
                for q in lms:
                    q.x, q.y = 0.75 + (q.x - 0.75) * k, 0.6 + (q.y - 0.6) * k
            return lms
        self.pose = nearer
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(t0, {0: p1})
        comes = (self._still(0.75), lambda t: True, 2.0)
        self.assertEqual(self._run(2.1, {0: p1, 1: comes}), {0})
        self.assertEqual(self._run(4.0, {0: p1, 1: comes}), {0, 1}, "they stopped and dance")

    def test_a_dancer_stepping_from_side_to_side_joins(self):
        # 0.125 of the picture is about 0.4 m here: 0.4 and 0.5 m to each side, whatever the moment they came in view
        p1 = (self._still(0.2), lambda t: True, 2.0)

        def light_arms(i, lms):
            if i == 1:
                for k, side in ((15, -1), (16, 1)):
                    x, y = lms[11].x + 0.05 + side * 0.10, 0.30
                    lms[k] = SimpleNamespace(x=x + 0.5 * (lms[k].x - x), y=y + 0.5 * (lms[k].y - y), z=0.0,
                                             visibility=0.95, presence=0.95)
            return lms

        for amp, period, phase in ((0.125, 4.0, 0.0), (0.125, 3.0, 0.4), (0.156, 4.0, 0.25), (0.156, 6.0, 0.7)):
            with self.subTest(amp=amp, period=period):
                self.setUp()
                self.pose, self.hz = light_arms, 0.8
                self._run(1.0, {0: p1})
                p2 = (lambda t, a=amp, p=period, f=phase: 0.7 + a * math.sin(2 * math.pi * (t / p + f)), lambda t: True, 2.2)
                self.assertEqual(self._run(4.5, {0: p1, 1: p2}), {0, 1})

    def test_someone_strolling_past_or_coming_in_to_watch_never_joins(self):
        p1 = (self._still(0.1), lambda t: True, 2.0)
        for speed in (0.16, 0.22, 0.31):           # about 0.5, 0.7 and 1 m/s
            with self.subTest(speed=speed):
                self.setUp()
                self._run(1.0, {0: p1})

                def at(t, v=speed, t0=self.t):
                    return min(0.95, 0.3 + v * (t - t0))
                past = (at, lambda t, at=at: at(t) < 0.95, 2.3)
                for _ in range(40):
                    self.assertEqual(self._run(0.2, {0: p1, 1: past}), {0})

    def test_a_squat_or_shaky_feet_are_not_dancing(self):
        p1, watcher = (self._still(0.3), lambda t: True, 2.0), (self._still(0.75), lambda t: False, 2.3)
        rnd = random.Random(3)

        def squat(i, lms):
            if i == 1 and 2.0 < self.t < 3.4:
                for k in (*range(25), 25, 26):     # everything above the feet goes down and up once
                    lms[k] = SimpleNamespace(**{**vars(lms[k]), "y": lms[k].y + 0.18 * math.sin(math.pi * (self.t - 2.0) / 1.4)})
            return lms

        def shaky(i, lms):
            if i == 1:                             # 1 cm everywhere, 3 cm in the feet
                for k, p in enumerate(lms):
                    size, y = (0.009, 0.85) if k in (27, 28) else (0.003, p.y)
                    lms[k] = SimpleNamespace(x=p.x + rnd.gauss(0, size), y=y + rnd.gauss(0, size), z=0.0,
                                             visibility=0.95, presence=0.95)
            return lms

        for pose, fps in ((squat, 30.0), (shaky, 30.0), (shaky, 60.0)):
            with self.subTest(pose=pose.__name__, fps=fps):
                self.setUp()
                self.pose, self.fps = pose, fps
                for _ in range(20):
                    self.assertEqual(self._run(0.4, {0: p1, 1: watcher}), {0})

    def test_someone_walking_past_swinging_their_arms_never_joins(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        t0 = self.t
        walker = (lambda t: 0.05 + 0.25 * (t - t0), lambda t: True, 2.0)   # crosses the picture in ~4 s
        self.assertEqual(self._run(3.5, {0: p1, 1: walker}), {0})

    def test_a_player_found_again_in_another_slot_keeps_playing(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(2.0, {0: p1})
        # the same dancer, now in slot 1 (lost from slot 0 and re-acquired), standing still for a moment
        same = (self._still(0.31), lambda t: False, 2.0)
        self.assertEqual(self._run(0.1, {1: same}), {1})

    def test_a_second_pose_on_the_player_takes_over_when_the_first_is_lost(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(2.0, {0: p1})
        dup = (self._still(0.32), lambda t: True, 2.0)
        self.assertEqual(self._run(0.5, {0: p1, 1: dup}), {0}, "the second pose stays out while the player is followed")
        self.assertEqual(self._run(0.1, {1: dup}), {1})

    def test_a_second_pose_on_the_player_takes_over_after_they_crouch_away(self):
        # The player crouches: their own pose froze and is lost, the second pose followed them down
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(2.0, {0: p1})
        dup = (self._still(0.31), lambda t: True, 2.0)
        self.assertEqual(self._run(0.5, {0: p1, 1: dup}), {0})
        crouched = (self._still(0.55), lambda t: True, 2.0)
        self._run(0.3, {0: p1, 1: crouched})  # moved off the frozen pose before it was dropped
        self.assertEqual(self._run(0.1, {1: crouched}), {1}, "the pose that sat on the player keeps playing")

    def test_a_watcher_who_never_sat_on_the_player_does_not_inherit_it(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        watcher = (self._still(0.75), lambda t: False, 2.3)
        self._run(3.0, {0: p1, 1: watcher})
        self.assertEqual(self._run(0.5, {1: watcher}), set())

    def test_a_watcher_elsewhere_does_not_inherit_a_lost_place(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(2.0, {0: p1})
        watcher = (self._still(0.75), lambda t: False, 2.3)
        self._run(1.0, {0: p1, 1: watcher})
        self.assertEqual(self._run(1.0, {1: watcher}), set())

    def test_a_lost_place_expires(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(2.0, {0: p1})
        watcher = (self._still(0.32), lambda t: False, 2.3)
        self._run(SkalitzTracker.ADMIT_HANDOVER_S + 0.5, {})
        self.assertEqual(self._run(1.0, {1: watcher}), {1}, "an empty game: the first one in plays at once")

    def test_stereo_someone_dancing_far_behind_does_not_join(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1}, stereo=True)
        far = (self._still(0.75), lambda t: True, 4.0)
        self.assertEqual(self._run(4.0, {0: p1, 1: far}, stereo=True), {0})
        near = (self._still(0.75), lambda t: True, 2.6)
        self.assertEqual(self._run(4.0, {0: p1, 2: near}, stereo=True), {0, 2})

    def test_a_player_standing_still_while_another_dances_leaves_and_comes_back(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(0.5, {0: p1})
        p2 = (self._still(0.75), lambda t: True, 2.0)
        self.assertEqual(self._run(3.0, {0: p1, 1: p2}), {0, 1})
        p2_still = (self._still(0.75), lambda t: False, 2.0)
        self.assertEqual(self._run(12.0, {0: p1, 1: p2_still}), {0, 1}, "a pause in the song keeps them in")
        self.assertEqual(self._run(8.0, {0: p1, 1: p2_still}), {0})
        self.assertEqual(self._run(3.0, {0: p1, 1: p2}), {0, 1})

    def test_a_player_stepping_with_arms_down_stays_in(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(0.5, {0: p1})
        p2 = (self._still(0.75), lambda t: True, 2.0)
        self._run(3.0, {0: p1, 1: p2})
        steps_only = (self._still(0.75), lambda t: False, 2.0, lambda t: True)
        self.assertEqual(self._run(30.0, {0: p1, 1: steps_only}), {0, 1})

    def test_time_not_seen_does_not_count_as_standing_still(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(0.5, {0: p1})
        p2 = (self._still(0.75), lambda t: True, 2.0)
        self._run(3.0, {0: p1, 1: p2})
        t0 = self.t
        # still, and lost in an overlap for 3 s of every 4: 20 s, but only ~5 s seen standing still
        hidden = (self._still(0.75), lambda t: False, 2.0, lambda t: False, lambda t: (t - t0) % 4.0 < 3.0)
        self.assertIn(1, self._run(20.0, {0: p1, 1: hidden}) | {1})
        self.assertTrue(self.tr._admission[1]["in_game"])

    def test_a_watcher_left_alone_still_has_to_dance_to_play(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(0.5, {0: p1})
        watcher = (self._still(0.75), lambda t: False, 2.0)
        self.assertEqual(self._run(3.0, {0: p1, 1: watcher}), {0})
        self.assertEqual(self._run(5.0, {1: watcher}), set(), "the player left; the watcher does not take over")
        self.assertEqual(self._run(2.5, {1: (self._still(0.75), lambda t: True, 2.0)}), {1})

    def test_a_new_player_after_everyone_left_plays_at_once(self):
        p1 = (self._still(0.3), lambda t: True, 2.0)
        self._run(1.0, {0: p1})
        self._run(1.0, {})
        self.assertEqual(self._run(0.1, {2: (self._still(0.5), lambda t: False, 2.0)}), {2})


if __name__ == "__main__":
    unittest.main()
