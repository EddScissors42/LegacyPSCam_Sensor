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
