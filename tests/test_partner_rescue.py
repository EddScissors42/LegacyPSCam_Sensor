"""2P: two dancers close together read as one by the whole-picture search; a masked crop re-finds the other."""
import unittest
from types import SimpleNamespace

import numpy as np

from skalitz.engine.tracker import SkalitzTracker
from skalitz.types import RawPoseDetection
from tests.test_phase2_4p_engine import _make_person_landmarks


class _Backend:
    supports_bgr_crops = True

    def __init__(self, answer_x):
        self.answer_x = answer_x      # where the crop "finds" a person (None: nobody)
        self.calls = []

    def crops_ready(self):
        return True

    def detect_video_crops(self, img, ts, boxes, max_crop_w=256, src_is_bgr=False, slot_indices=None):
        self.calls.append((img.copy(), boxes, slot_indices))
        if self.answer_x is None:
            return [(None, boxes[0])]
        x0, y0, x1, y1 = boxes[0]
        full = _make_person_landmarks(self.answer_x)
        crop = [SimpleNamespace(x=(lm.x - x0) / (x1 - x0), y=(lm.y - y0) / (y1 - y0), z=0.0, visibility=.95,
                                presence=.95) for lm in full]
        return [(RawPoseDetection(world_landmarks=None, norm_landmarks=crop, segmentation_mask=None), boxes[0])]


def _tracker(backend, xs=(0.40, 0.58)):
    tr = SkalitzTracker.__new__(SkalitzTracker)
    tr.max_players, tr.cfg, tr.backend, tr.segmentation_mode = max(2, len(xs)), {}, backend, "geometric"
    tr._path_counts, tr._squad_seed, tr._squad_seed_frames = {}, [], 0
    tr.slots = [SimpleNamespace(is_currently_tracked=True, last_norm_landmarks=_make_person_landmarks(x)) for x in xs]
    return tr


def _found(x):
    return [RawPoseDetection(world_landmarks=None, norm_landmarks=_make_person_landmarks(x), segmentation_mask=None)]


class TestPartnerRescue(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((480, 640, 3), 200, np.uint8)

    def test_close_partner_is_re_found_in_a_masked_crop(self):
        be = _Backend(answer_x=0.59)
        tr = _tracker(be)
        out = tr._rescue_lost_partner(self.frame, 1000, _found(0.41))
        self.assertEqual(len(out), 2)
        img, boxes, slots = be.calls[0]
        self.assertEqual(slots, [1], "the missing dancer's own crop detector")
        self.assertTrue(boxes[0][0] <= 0.58 <= boxes[0][2])
        self.assertEqual(tuple(img[int(.36 * 480), int(.41 * 640)]), (114, 114, 114), "found dancer painted over")
        self.assertEqual(tuple(img[int(.36 * 480), int(.66 * 640)]), (200, 200, 200), "partner left visible")
        self.assertEqual(tr._path_counts["rescue"], 1)

    def test_the_same_dancer_found_again_is_not_added(self):
        tr = _tracker(_Backend(answer_x=0.42))
        self.assertEqual(len(tr._rescue_lost_partner(self.frame, 1000, _found(0.41))), 1)

    def test_nothing_found_or_nobody_missing_changes_nothing(self):
        be = _Backend(answer_x=None)
        self.assertEqual(len(_tracker(be)._rescue_lost_partner(self.frame, 1000, _found(0.41))), 1)
        be2 = _Backend(answer_x=0.59)
        self.assertEqual(len(_tracker(be2)._rescue_lost_partner(self.frame, 1000, _found(0.41) + _found(0.58))), 2)
        self.assertEqual(be2.calls, [], "both found: no rescue crop")
        solo = _tracker(be2, xs=(0.40,))
        self.assertEqual(len(solo._rescue_lost_partner(self.frame, 1000, _found(0.41))), 1)
        self.assertEqual(be2.calls, [], "the only dancer, where they were")

    def test_one_dancer_followed_and_somebody_else_found(self):
        tr = _tracker(_Backend(answer_x=0.31), xs=(0.30,))
        out = tr._rescue_lost_partner(self.frame, 1000, _found(0.70))
        self.assertEqual(len(out), 2, "the dancer is still there: two people")
        self.assertEqual([tr._shoulder_centre(d.norm_landmarks)[0] for d in tr._squad_seed], [0.70])
        gone = _tracker(_Backend(answer_x=None), xs=(0.30,))
        self.assertEqual(gone._rescue_lost_partner(self.frame, 1000, _found(0.70)), [], "nobody moves that far in a frame")
        gone.slots[0]._dt_since_detection = 0.13
        self.assertEqual(len(gone._rescue_lost_partner(self.frame, 1000, _found(0.70))), 1, "they changed place")
        self.assertEqual(gone._squad_seed_frames, 0)

    def test_a_newcomer_waits_while_a_dancer_just_seen_is_missing(self):
        """Two dancers and, in one frame, only somebody else found: they got the slot of the dancer not looked for."""
        be = _Backend(answer_x=0.30)
        tr = _tracker(be, xs=(0.30, 0.52))
        tr.max_players = 4
        tr.slots[0]._dt_since_detection = 0.03
        out = tr._rescue_lost_partner(self.frame, 1000, _found(0.80))
        self.assertEqual([round(tr._shoulder_centre(d.norm_landmarks)[0], 2) for d in out], [0.30])
        self.assertEqual(be.calls[0][2], [0], "the longest unseen first")
        tr.slots[1]._dt_since_detection = 0.20
        tr.slots[0]._dt_since_detection = 0.25
        self.assertEqual(len(tr._rescue_lost_partner(self.frame, 1000, _found(0.80))), 2, "gone for a while: let them in")

    def test_a_second_pose_on_the_dancer_found_is_not_a_third_person(self):
        tr = _tracker(_Backend(answer_x=0.58))
        tr.max_players = 4
        out = tr._rescue_lost_partner(self.frame, 1000, _found(0.41) + _found(0.42))
        self.assertEqual([round(tr._shoulder_centre(d.norm_landmarks)[0], 2) for d in out], [0.41, 0.58])

    def test_three_dancers_the_one_not_found_is_looked_for(self):
        be = _Backend(answer_x=0.50)
        tr = _tracker(be, xs=(0.25, 0.50, 0.75))
        out = tr._rescue_lost_partner(self.frame, 1000, _found(0.26) + _found(0.74))
        self.assertEqual(len(out), 3)
        self.assertEqual(be.calls[0][2], [1])
        for x in (0.26, 0.74):
            self.assertEqual(tuple(be.calls[0][0][int(.36 * 480), int(x * 640)]), (114, 114, 114), "both are painted over")


if __name__ == "__main__":
    unittest.main()
