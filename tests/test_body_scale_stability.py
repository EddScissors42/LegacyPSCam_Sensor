"""
The body keeps its size when the dancer walks up to the PC (feet out of the picture) and back.

In the sessions of 2026-12-26 and 2026-12-29 the height scale was corrected from the learned bones whenever the
ankles were hidden. Those bones are measured on the already scaled skeleton, so the correction chased itself down:
the arms sent to the game got shorter and stayed short. The size change could then pass for a new dancer.
"""
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skalitz.engine.player_slot import PlayerSlotState  # noqa: E402
from tests.test_player_slot_characterization import BASE_CFG, FRAME, _call, _Clock, dancer  # noqa: E402

FEET_HIDDEN = dict.fromkeys(range(27, 33), 0.05)


class _Session:
    """One real player slot fed with a synthetic dancer whose true size is `size`."""

    def __init__(self):
        self.clock = _Clock()
        self.slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG))
        self.t = 0
        self.switches = 0

    def dance(self, seconds, size=1.0, frame=FRAME, **kw):
        arms = []
        with mock.patch("time.perf_counter", self.clock), contextlib.redirect_stdout(io.StringIO()):
            for _ in range(int(seconds * 30)):
                self.clock.advance()
                world, norm = dancer(self.t / 30.0, **kw)
                for p in world:
                    p.x, p.y, p.z = p.x * size, p.y * size, p.z * size
                pf = _call(self.slot, world, norm, enforce_single_person_gate=True, frame_bgr=frame)
                self.t += 1
                self.switches += self.slot.body_cache.last_switch_detected
                if pf is not None:
                    j = pf.kinect_joints
                    arms.append(math.dist(j[8][:3], j[9][:3]))
        return sorted(arms)[len(arms) // 2]

    def leave(self, seconds=3.0):
        with mock.patch("time.perf_counter", self.clock), contextlib.redirect_stdout(io.StringIO()):
            for _ in range(int(seconds * 30)):
                self.clock.advance()
                self.slot.handle_missing(dt=1.0 / 30.0, frame_w=640, frame_h=480)


class TestBodyScaleStability(unittest.TestCase):
    def test_a_minute_near_the_pc_without_feet_keeps_the_size(self):
        s = _Session()
        s.dance(4)
        arm = s.dance(4)
        scale = s.slot.calibrator.scale
        self.assertEqual(s.slot.calibrator.calibration_tier, "full_body")
        s.dance(60, vis=FEET_HIDDEN)
        self.assertAlmostEqual(s.slot.calibrator.scale, scale, delta=0.01 * scale)
        self.assertAlmostEqual(s.dance(4), arm, delta=0.03 * arm)
        self.assertEqual(s.switches, 0)

    def test_the_same_dancer_reading_smaller_without_leaving_is_not_a_switch(self):
        s = _Session()
        s.dance(4)
        torso = s.slot.body_cache.get_bone_length("torso")
        s.dance(3, size=0.74)
        self.assertEqual(s.switches, 0)
        self.assertGreater(s.slot.body_cache.get_bone_length("torso"), 0.9 * torso, "learned body kept")

    def test_another_dancer_after_an_absence_gets_a_new_body_and_scale(self):
        s = _Session()
        s.dance(4, size=1.25)
        torso = s.slot.body_cache.get_bone_length("torso")     # (the synthetic arms are not rigid)
        s.leave()
        s.dance(5, size=0.94)
        self.assertEqual(s.switches, 1)
        self.assertEqual(s.slot.calibrator.calibration_tier, "full_body")
        # Everyone is drawn at the configured height: the smaller world pose gets a larger scale
        self.assertAlmostEqual(s.slot.body_cache.get_bone_length("torso"), torso, delta=0.02 * torso)

    def test_a_taller_dancer_after_a_shorter_one(self):
        s = _Session()
        s.dance(4, size=0.94)
        torso = s.slot.body_cache.get_bone_length("torso")
        s.leave()
        s.dance(5, size=1.25)
        self.assertEqual(s.switches, 1)
        self.assertAlmostEqual(s.slot.body_cache.get_bone_length("torso"), torso, delta=0.02 * torso)

    def test_starting_at_the_desk_ends_with_the_same_body(self):
        ref = _Session()
        ref.dance(8)
        desk = _Session()
        desk.dance(8, vis=dict.fromkeys(range(23, 33), 0.05))
        self.assertNotEqual(desk.slot.calibrator.calibration_tier, "full_body")
        desk.dance(8)
        self.assertEqual(desk.switches, 0)
        for bone in ("shoulder_width", "upper_arm", "torso"):
            want = ref.slot.body_cache.get_bone_length(bone)
            self.assertAlmostEqual(desk.slot.body_cache.get_bone_length(bone), want, delta=0.05 * want, msg=bone)

    def test_identity_lock_giving_up_counts_as_an_absence(self):
        s = _Session()
        room = np.zeros_like(FRAME)
        room[:, :320] = (40, 120, 200)      # one shirt on the left, another on the right
        room[:, 320:] = (200, 60, 30)
        s.dance(4, size=1.25, frame=room, cx=0.25)
        s.dance(6, size=0.94, frame=room, cx=0.75)      # no empty frame in between
        self.assertEqual(s.switches, 1)

    def test_an_empty_room_before_the_first_dancer_is_not_an_absence(self):
        s = _Session()
        s.leave(1.0)
        s.dance(4)
        s.dance(3, size=0.74)
        self.assertEqual(s.switches, 0)

    def test_the_same_dancer_after_an_absence_keeps_the_body(self):
        s = _Session()
        s.dance(4)
        scale = s.slot.calibrator.scale
        s.leave()
        s.dance(4)
        self.assertEqual(s.switches, 0)
        self.assertAlmostEqual(s.slot.calibrator.scale, scale, delta=0.01 * scale)


if __name__ == "__main__":
    unittest.main()
