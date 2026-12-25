"""
A dancer crouching, kneeling or on the floor is not a new dancer. The 1P switch detector reset the learned
bones whenever torso or shoulders diverged 22% for 1 s, and a crouch shrinks the torso by more than that: on
2026-12-25 it fired while the dancer was on the floor and the skeleton lost its bone lengths there. It now
only counts upright frames.
"""
from __future__ import annotations

import unittest

from skalitz.kinematics.body_cache import SessionBodyCache


def _pose(k=1.0, crouch=0.0, lean=0.0):
    """Kinect-space dancer (y up). `crouch` lowers the hips onto the knees; `lean` tilts the spine forward (m)."""
    j = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
    hip_y = 1.00 - crouch
    j[0] = (0.0, hip_y, 2.00, 0.95)
    top = (0.0, hip_y + 0.50 * k, 2.00 - lean)
    j[20] = (*top, 0.95)
    j[3] = (top[0], top[1] + 0.24 * k, top[2], 0.95)
    j[4] = (-0.20 * k, top[1], top[2], 0.95)
    j[8] = (0.20 * k, top[1], top[2], 0.95)
    for sh, sign in ((4, -1), (8, 1)):
        el = (j[sh][0] + sign * 0.30 * k, j[sh][1], j[sh][2], 0.95)
        wr = (el[0] + sign * 0.25 * k, el[1], el[2], 0.95)
        j[sh + 1], j[sh + 2], j[sh + 3] = el, wr, (wr[0] + sign * 0.09 * k, wr[1], wr[2], 0.95)
    knee_y = hip_y - 0.42 * k if crouch == 0 else hip_y - 0.05
    for hp, sign in ((12, -1), (16, 1)):
        j[hp] = (sign * 0.12 * k, hip_y, 2.00, 0.95)
        j[hp + 1] = (sign * 0.12 * k, knee_y, 2.00 - (0.35 if crouch else 0.0), 0.95)
        j[hp + 2] = (sign * 0.12 * k, 1.00 - 0.82 * k, 2.00, 0.95)
        j[hp + 3] = (sign * 0.12 * k, 1.00 - 0.82 * k, 1.86, 0.95)
    return j


def _learned():
    bc = SessionBodyCache()
    for _ in range(40):
        bc.observe(_pose())
    return bc


def _switches(bc, pose, frames=45):
    return any(bc.observe(pose) is None and bc.last_switch_detected for _ in range(frames))


class TestFloorPosture(unittest.TestCase):
    def test_a_smaller_dancer_standing_is_still_a_switch(self):
        self.assertTrue(_switches(_learned(), _pose(k=0.75)))

    def test_the_same_dancer_crouching_or_bent_over_is_not(self):
        for name, pose in (
            ("crouch", _pose(crouch=0.40, lean=0.0)),
            ("bent over", _pose(lean=0.30)),
            ("crouch with a short-looking torso", _pose(k=0.75, crouch=0.40)),
        ):
            with self.subTest(name):
                bc = _learned()
                self.assertFalse(_switches(bc, pose))
                self.assertIsNotNone(bc._bones["torso"].value, "bones kept")


class TestLoneDancerSilhouetteIn4P(unittest.TestCase):
    def test_whole_picture_search_keeps_the_neural_silhouette(self):
        """In elastic 4P a lone dancer being lost or found again goes through this search (on the floor, say);
        without the neural mask there, their silhouette turned into the anatomical figure at those moments."""
        try:
            from pose_backends.mediapipe.backend import MediaPipePoseBackend
        except Exception as exc:  # pragma: no cover - mediapipe missing
            self.skipTest(f"MediaPipe unavailable: {exc}")
        be = MediaPipePoseBackend.__new__(MediaPipePoseBackend)
        be.detection_confidence, be.use_segmentation = .5, True
        for players in (1, 2, 4):
            be.max_players = players
            self.assertTrue(be._main_detector_params(False)[4], players)
        be.use_segmentation = False  # the tracker turns it off for 3+ dancers tracked / geometric mode
        be.max_players = 4
        self.assertFalse(be._main_detector_params(False)[4])


if __name__ == "__main__":
    unittest.main()


def _box_pose(x0, y0, x1, y1, sh_y=None):
    """33 landmarks spread over the box; shoulders (11, 12) at `sh_y` (default: near the top)."""
    from types import SimpleNamespace
    pts = []
    for k in range(33):
        fx, fy = (k % 6) / 5.0, (k // 6) / 5.0
        pts.append(SimpleNamespace(x=x0 + fx * (x1 - x0), y=y0 + min(1.0, fy) * (y1 - y0), z=0.0,
                                   visibility=0.9, presence=0.9))
    sy = y0 + 0.15 * (y1 - y0) if sh_y is None else sh_y
    pts[11].x, pts[11].y = x0 + 0.3 * (x1 - x0), sy
    pts[12].x, pts[12].y = x0 + 0.7 * (x1 - x0), sy
    return pts


class TestSecondPoseOnAFloorDancer(unittest.TestCase):
    """2026-12-25 09:49: seated on the floor, MediaPipe fitted a second, half-height pose on the dancer's legs.
    It went into the game while the real pose was lost, and the dancer came back as P2."""

    def _setup(self, stereo_dz=0.0):
        from types import SimpleNamespace
        from tests.test_game_slots import _frame, _tracker
        tr = _tracker()
        body = _box_pose(0.40, 0.45, 0.64, 0.95)                 # the seated dancer
        legs = _box_pose(0.43, 0.72, 0.62, 0.94, sh_y=0.74)       # the extra pose on the folded legs
        tr.slots = [SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=lm) for lm in (legs, body)]
        tr.slots += [SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None) for _ in range(2)]

        def _reset(i):
            tr.slots[i].is_currently_tracked, tr.slots[i].last_norm_landmarks = False, None

        for i, sl in enumerate(tr.slots):
            sl.reset = (lambda i=i, **_k: _reset(i))
        tr._admission[0].update(in_game=True, since=1.0, last_active=9.0)   # the leg pose got into the game
        tr._game_slot_of = {0: 0}
        out = [_frame(0, legs), _frame(1, body), None, None]
        out[1] = out[1].__class__(**{**out[1].__dict__, "center_z": 2.0 + stereo_dz})
        return tr, out

    def _run(self, tr, out, stereo):
        for k in range(15):
            res = tr._release_duplicate_slots(tr.slots, out, 10.0 + k / 30.0, stereo=stereo)
            out = [r if tr.slots[i].is_currently_tracked else None for i, r in enumerate(res)]
        return out

    def test_the_whole_body_keeps_the_slot_and_the_game_slot(self):
        tr, out = self._setup()
        out = self._run(tr, out, stereo=True)
        self.assertIsNone(out[0], "the pose on the legs is released")
        self.assertIsNotNone(out[1])
        self.assertTrue(tr._admission[1]["in_game"])
        self.assertEqual(tr._game_slot_of, {1: 0}, "the dancer stays P1 in the game")

    def test_a_smaller_person_behind_is_not_a_second_pose(self):
        tr, out = self._setup(stereo_dz=1.2)
        out = self._run(tr, out, stereo=True)
        self.assertIsNotNone(out[0])
        self.assertIsNotNone(out[1])

    def test_the_probe_does_not_call_it_a_second_dancer(self):
        from types import SimpleNamespace
        from tests.test_game_slots import _tracker
        tr = _tracker()
        tr.slots[0].is_currently_tracked = True
        tr.slots[0].last_norm_landmarks = _box_pose(0.40, 0.45, 0.64, 0.95)
        legs = SimpleNamespace(norm_landmarks=_box_pose(0.43, 0.72, 0.62, 0.94, sh_y=0.74))
        other = SimpleNamespace(norm_landmarks=_box_pose(0.05, 0.40, 0.25, 0.95))
        self.assertEqual(tr._probe_newcomers([legs]), [])
        self.assertEqual(tr._probe_newcomers([legs, other]), [other], "a real second dancer still counts")
