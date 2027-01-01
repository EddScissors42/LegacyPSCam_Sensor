"""2P crops: split at the line between the dancers, and the probe's newcomer seeding crops (far dancers)."""
import unittest
from types import SimpleNamespace

from skalitz.engine.tracker import SkalitzTracker


def _body(cx: float, half_w: float, vis: float = 0.95):
    """33 landmarks spread over [cx - half_w, cx + half_w], shoulders 0.05 either side of cx."""
    lms = []
    for i in range(33):
        x = cx - half_w + 2.0 * half_w * (i % 11) / 10.0
        lms.append(SimpleNamespace(x=x, y=0.3 + 0.6 * i / 32.0, z=0.0, visibility=vis, presence=vis))
    lms[11] = SimpleNamespace(x=cx + 0.05, y=0.35, z=0.0, visibility=vis, presence=vis)
    lms[12] = SimpleNamespace(x=cx - 0.05, y=0.35, z=0.0, visibility=vis, presence=vis)
    return lms


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class TestDuoSplit(unittest.TestCase):
    def test_wide_stage_boxes_are_cut_at_the_midline(self):
        left, right = _body(0.30, 0.16), _body(0.72, 0.16)
        boxes = [SkalitzTracker._compute_hysteresis_stage_box(l, None, 0, min_w=0.38, pad_x_min=0.14)[0] for l in (left, right)]
        self.assertGreater(_iou(*boxes), 0.24)  # the old 2P limit: these crops went to the slow full-frame search
        split = SkalitzTracker._split_duo_boxes(boxes, (left, right))
        self.assertIsNotNone(split)
        self.assertLess(_iou(*split), 0.1)
        self.assertGreaterEqual(split[0][2], 0.46)   # the left dancer's own landmarks stay inside
        self.assertLessEqual(split[1][0], 0.56)      # and the right one's
        self.assertLessEqual(split[0][2], 0.52 + SkalitzTracker.DUO_SPLIT_MARGIN + 1e-9)

    def test_slot_order_does_not_matter(self):
        left, right = _body(0.30, 0.16), _body(0.72, 0.16)
        boxes = [SkalitzTracker._compute_hysteresis_stage_box(l, None, 0, min_w=0.38, pad_x_min=0.14)[0] for l in (right, left)]
        split = SkalitzTracker._split_duo_boxes(boxes, (right, left))
        self.assertLess(_iou(*split), 0.1)
        self.assertLessEqual(split[1][2], 0.52 + SkalitzTracker.DUO_SPLIT_MARGIN + 1e-9)

    def test_overlapping_hands_leave_the_boxes_to_the_overlap_limit(self):
        a, b = _body(0.40, 0.15), _body(0.60, 0.15)
        boxes = [SkalitzTracker._compute_hysteresis_stage_box(l, None, 0, min_w=0.38, pad_x_min=0.14)[0] for l in (a, b)]
        self.assertEqual(SkalitzTracker._split_duo_boxes(boxes, (a, b)), boxes)


class TestSeedCropPlan(unittest.TestCase):
    def _tracker(self, n_tracked: int, max_players: int):
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = max_players
        tr.backend = SimpleNamespace(supports_bgr_crops=True, detect_video_crops=lambda *a, **k: [])
        tr.slots = [SimpleNamespace(is_currently_tracked=i < n_tracked, last_norm_landmarks=_body(0.2 + 0.25 * i, 0.06) if i < n_tracked else None) for i in range(4)]
        tr._squad_seed_frames = SkalitzTracker.SQUAD_SEED_FRAMES
        return tr

    def test_far_newcomer_gets_a_crop_next_to_the_followed_dancer(self):
        tr = self._tracker(1, 2)
        tr._squad_seed = [SimpleNamespace(norm_landmarks=_body(0.75, 0.06))]
        boxes, indices = tr._seed_crop_plan()
        self.assertEqual(indices, [0, 1])
        self.assertEqual(len(boxes), 2)

    def test_seed_on_a_followed_dancer_ends_the_seeding(self):
        tr = self._tracker(2, 4)
        tr._squad_seed = [SimpleNamespace(norm_landmarks=_body(0.46, 0.06))]
        self.assertIsNone(tr._seed_crop_plan())
        self.assertEqual(tr._squad_seed_frames, 0)

    def test_third_dancer_takes_the_first_empty_slot(self):
        tr = self._tracker(2, 4)
        tr._squad_seed = [SimpleNamespace(norm_landmarks=_body(0.85, 0.06))]
        boxes, indices = tr._seed_crop_plan()
        self.assertEqual(indices, [0, 1, 2])
        for i, b in enumerate(boxes):       # two people in one crop: the same one found twice
            self.assertEqual([c for c in (0.20, 0.45, 0.85) if b[0] < c < b[2]], [(0.20, 0.45, 0.85)[i]])


if __name__ == "__main__":
    unittest.main()
