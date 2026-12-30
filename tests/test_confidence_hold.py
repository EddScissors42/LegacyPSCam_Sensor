"""
Published joint confidence hold (skalitz/kinematics/confidence_hold.py): short dips never reach the game, a joint the
camera really lost drops at once, and nothing but the published confidence changes.
"""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from skalitz.engine.player_slot import PlayerSlotState  # noqa: E402
from skalitz.kinematics.confidence_hold import JOINT_SOURCES, JointConfidenceHold  # noqa: E402
from skalitz.kinematics.landmarks import (  # noqa: E402
    ANKLE_LEFT,
    FOOT_LEFT,
    JOINT_COUNT,
    KNEE_LEFT,
    KNEE_RIGHT,
    LEFT_ANKLE,
    LEFT_KNEE,
)

DT = 1.0 / 30.0
TRACKED = 0.38  # confToTrackingState in tools/legacy20_src/legacy20.cpp


def joints(conf=0.9, **over):
    out = [(0.01 * j, 1.0, 2.0, conf) for j in range(JOINT_COUNT)]
    for j, c in over.items():
        out[int(j[1:])] = (*out[int(j[1:])][:3], c)
    return out


def landmarks(vis=0.9, x=0.5, only=None):
    return [
        SimpleNamespace(x=x if only is None or i in only else 0.5, y=0.5, z=0.0,
                        visibility=vis if only is None or i in only else 0.9)
        for i in range(33)
    ]


class TestHold(unittest.TestCase):
    def setUp(self):
        self.hold = JointConfidenceHold()
        self.hold.apply(joints(), DT, landmarks())

    def _knee(self, conf, dt=DT, lm=None):
        return self.hold.apply(joints(j13=conf), dt, lm if lm is not None else landmarks())[KNEE_LEFT][3]

    def test_200_ms_dip_stays_tracked_and_positions_are_untouched(self):
        for _ in range(6):
            src = joints(j13=0.15)
            got = self.hold.apply(src, DT, landmarks(vis=0.15, only={LEFT_KNEE}))
            self.assertGreaterEqual(got[KNEE_LEFT][3], TRACKED)
            self.assertEqual([j[:3] for j in got], [j[:3] for j in src])
        self.assertAlmostEqual(self._knee(0.92), 0.92)

    def test_long_dip_is_released(self):
        got = [self._knee(0.2) for _ in range(30)]
        first_low = next(i for i, c in enumerate(got) if c < TRACKED)
        self.assertLess((first_low + 1) * DT, 0.55)
        self.assertAlmostEqual(got[-1], 0.2, delta=0.01)
        self.assertEqual(got, sorted(got, reverse=True))

    def test_same_time_at_60_fps(self):
        def low_after(dt):
            h = JointConfidenceHold()
            h.apply(joints(), dt, landmarks())
            n = 0
            while h.apply(joints(j13=0.2), dt, landmarks())[KNEE_LEFT][3] >= TRACKED:
                n += 1
            return n * dt

        self.assertAlmostEqual(low_after(1 / 30), low_after(1 / 60), delta=0.05)

    def test_really_lost_joint_drops_at_once(self):
        for lm in (
            landmarks(vis=0.05, only={LEFT_KNEE}),
            landmarks(x=1.2, only={LEFT_KNEE}),
            landmarks(x=float("nan"), only={LEFT_KNEE}),
            landmarks(vis=float("nan"), only={LEFT_KNEE}),
        ):
            self._knee(0.9)
            self.assertAlmostEqual(self._knee(0.2, lm=lm), 0.2)
            self.assertAlmostEqual(self._knee(0.2), 0.2)  # and it does not come back by itself

    def test_one_leg_does_not_hold_the_other(self):
        got = self.hold.apply(joints(j13=0.2, j17=0.2), DT, landmarks(vis=0.02, only={LEFT_KNEE}))
        self.assertAlmostEqual(got[KNEE_LEFT][3], 0.2)
        self.assertAlmostEqual(got[KNEE_RIGHT][3], 0.9)

    def test_joint_with_two_landmarks_is_lost_only_without_both(self):
        self.assertEqual(len(JOINT_SOURCES), JOINT_COUNT)
        heel, toe = 29, 31
        got = self.hold.apply(joints(j15=0.2), DT, landmarks(vis=0.02, only={toe}))
        self.assertAlmostEqual(got[FOOT_LEFT][3], 0.9)
        got = self.hold.apply(joints(j15=0.2), DT, landmarks(vis=0.02, only={toe, heel}))
        self.assertAlmostEqual(got[FOOT_LEFT][3], 0.2)

    def test_bad_confidence_and_dt_never_leak(self):
        for dt in (None, -1.0, float("nan"), float("inf"), 9.0):
            c = self._knee(float("nan"), dt=dt)
            self.assertTrue(math.isfinite(c) and 0.0 <= c <= 1.0, (dt, c))

    def test_presence_counts_as_well_as_visibility(self):
        lm = landmarks()
        lm[LEFT_KNEE].presence = 0.02
        self.assertAlmostEqual(self._knee(0.2, lm=lm), 0.2)

    def test_loss_follows_an_arm_whose_side_was_corrected(self):
        lm = landmarks(vis=0.02, only={15, 17, 19})  # the network's LEFT wrist and fingers are gone
        got = self.hold.apply(joints(j6=0.2, j10=0.2), DT, lm, hands_swapped=True)
        self.assertAlmostEqual(got[6][3], 0.9)
        self.assertAlmostEqual(got[10][3], 0.2)
        self.setUp()
        got = self.hold.apply(joints(j6=0.2, j10=0.2), DT, lm)
        self.assertAlmostEqual(got[6][3], 0.2)
        self.assertAlmostEqual(got[10][3], 0.9)

    def test_invented_joint_is_released_like_a_seen_one_and_ends_inferred(self):
        def ticks(guess):
            self.setUp()
            got = [
                self.hold.apply(joints(j14=0.35 if guess else 0.12), DT, landmarks(),
                                guessed={14: 0.12} if guess else None)[ANKLE_LEFT][3]
                for _ in range(40)
            ]
            return sum(c >= TRACKED for c in got), got[-1]

        self.assertEqual(ticks(True)[0], ticks(False)[0])
        self.assertAlmostEqual(ticks(True)[1], 0.35, delta=0.01)

    def test_coasting_floor_never_raises_a_joint(self):
        for _ in range(40):
            self._knee(0.2)
        got = [self.hold.apply(joints(j13=0.38), DT)[KNEE_LEFT][3] for _ in range(5)] + [self._knee(0.2)]
        self.assertLess(max(got), 0.25)

    def test_peek_never_publishes_the_coasting_floor(self):
        for _ in range(40):
            self._knee(0.2)
        self.assertLess(self.hold.peek(joints(j13=0.38))[KNEE_LEFT][3], 0.25)

    def test_peek_does_not_spend_the_hold(self):
        for _ in range(50):
            self.assertAlmostEqual(self.hold.peek(joints(j13=0.2))[KNEE_LEFT][3], 0.9)
        self.assertAlmostEqual(self._knee(0.2), 0.9)

    def test_reset_forgets_the_dancer(self):
        self.hold.reset()
        self.assertAlmostEqual(self._knee(0.2), 0.2)


class TestInTheSlot(unittest.TestCase):
    """Through the real per-frame pipeline."""

    def _run(self, cfg=None, dip=range(12, 17), dip_vis=0.15):
        from tests.test_player_slot_characterization import _call, dancer

        slot = PlayerSlotState(0, cfg=cfg) if cfg is not None else PlayerSlotState(0)
        frames = []
        for i in range(24):
            world, norm = dancer(i / 30.0)
            if i in dip:
                for lm in (world, norm):
                    for k in (LEFT_KNEE, LEFT_ANKLE, 29, 31):
                        lm[k].visibility = dip_vis
            frames.append(_call(slot, world, norm))
        return slot, frames

    def test_dip_is_hidden_only_when_enabled(self):
        _, on = self._run()
        _, off = self._run(cfg={"confidence_hold_enabled": False})
        self.assertTrue(all(f.body25["joints"][ANKLE_LEFT][3] >= TRACKED for f in on[12:17]))
        self.assertTrue(all(f.body25["joints"][ANKLE_LEFT][3] < TRACKED for f in off[12:17]))
        for a, b in zip(on, off, strict=True):
            self.assertEqual([j[:3] for j in a.body25["joints"]], [j[:3] for j in b.body25["joints"]])
            self.assertEqual(a.body25["orientations"], b.body25["orientations"])
            self.assertEqual(a.kinect_joints, a.body25["joints"])

    def test_filters_and_coasting_keep_the_raw_confidence(self):
        slot, frames = self._run(dip=range(20, 24))
        self.assertGreaterEqual(frames[-1].body25["joints"][ANKLE_LEFT][3], TRACKED)
        self.assertLess(slot.person_lock.coasting.last_joints_3d[ANKLE_LEFT][3], TRACKED)

    def test_unseen_wrist_is_not_held_when_the_engine_corrects_the_sides(self):
        from tests.test_player_slot_characterization import _call, dancer

        def run(flip):
            slot, states, fired = PlayerSlotState(0), [], 0
            for i in range(50):
                world, norm = dancer(i / 30.0)
                if i >= 40:
                    for lm in (world, norm):
                        for k in (15, 17, 19, 21):
                            lm[k].visibility = 0.05
                        if flip:
                            for a in (13, 15, 17, 19, 21):
                                lm[a], lm[a + 1] = lm[a + 1], lm[a]
                pf = _call(slot, world, norm)
                fired += bool(slot.smoother._last_tick_swapped or slot.wrist_flow.last_optical_unswapped)
                states.append((pf.body25["joints"][6][3] >= TRACKED, pf.body25["joints"][10][3] >= TRACKED))
            return states[40:], fired

        plain, none_fired = run(False)
        fixed, fired = run(True)
        self.assertEqual(none_fired, 0)
        self.assertGreater(fired, 0, "the scenario must make the engine correct the sides")
        self.assertEqual(plain, [(False, True)] * 10)
        self.assertEqual(fixed, plain)

    def test_staggered_ticks_do_not_flicker_a_lost_leg(self):
        from tests.test_player_slot_characterization import _call, dancer

        slot, states = PlayerSlotState(0), []
        for i in range(60):
            if i % 2:
                pf = slot.handle_missing(1 / 60, 640, 480, is_staggered_hold=True)
            else:
                world, norm = dancer(i / 60.0)
                if i >= 20:
                    for lm in (world, norm):
                        for k in (LEFT_KNEE, LEFT_ANKLE, 29, 31):
                            lm[k].visibility = 0.05
                pf = _call(slot, world, norm, dt_infer=1 / 60)
            states.append((pf.body25["joints"][KNEE_LEFT][3] >= TRACKED, pf.body25["joints"][KNEE_RIGHT][3] >= TRACKED))
        self.assertEqual(states[22:], [(False, True)] * 38)

    def test_hold_continues_while_coasting(self):
        slot, _ = self._run(dip=range(23, 24))
        pf = slot.handle_missing(DT, 640, 480)
        self.assertIsNotNone(pf)
        self.assertGreaterEqual(pf.body25["joints"][ANKLE_LEFT][3], TRACKED)


if __name__ == "__main__":
    unittest.main()
