"""
Regression tests for Phase 2 4-Player (4P) Skalitz & MediaPipe Engine:
  1. Pure-Python Hungarian linear assignment solver (`_solve_linear_assignment`) on 4x4, 4x6, 6x4.
  2. MultiPlayerAssociator 4P per-slot `last_crowded_slots` isolation (P1xP2 crowded left != P3/P4 right).
  3. Checkerboard 2+2 staggered 4P inference in `SkalitzTracker(max_players=4)` + auto-geometric 3P/4P.
  4. `StaticBackgroundRejector` 4P-safety (P2/P3/P4 standing still are NOT dropped; 5th ghost IS dropped).
  5. Exclusive 3P/4P `pose_landmarker_lite.task` resolver (offline SHA-256 + `normalize_variant("lite") == "full"`).
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from pose_backends.mediapipe.model_manager import ModelManager
from skalitz.engine.player_slot import PlayerSlotState
from skalitz.engine.tracker import SkalitzTracker
from skalitz.types import RawPoseDetection
from skalitz.vision.player_reid import (
    MultiPlayerAssociator,
    StaticBackgroundRejector,
    _solve_linear_assignment,
)


def _make_person_landmarks(cx: float, cy: float = 0.50, sh_half: float = 0.045):
    """Builds 33 plausible normalized human landmarks centered at (cx, cy)."""
    lms = [
        SimpleNamespace(x=cx, y=cy, z=0.0, visibility=0.95, presence=0.95)
        for _ in range(33)
    ]
    # Nose
    lms[0] = SimpleNamespace(x=cx, y=cy - 0.24, z=-0.05, visibility=0.95, presence=0.95)
    # Shoulders (11, 12)
    lms[11] = SimpleNamespace(x=cx - sh_half, y=cy - 0.14, z=0.0, visibility=0.95, presence=0.95)
    lms[12] = SimpleNamespace(x=cx + sh_half, y=cy - 0.14, z=0.0, visibility=0.95, presence=0.95)
    # Elbows (13, 14) & Wrists (15, 16)
    lms[13] = SimpleNamespace(x=cx - sh_half * 1.4, y=cy - 0.04, z=0.0, visibility=0.95, presence=0.95)
    lms[14] = SimpleNamespace(x=cx + sh_half * 1.4, y=cy - 0.04, z=0.0, visibility=0.95, presence=0.95)
    lms[15] = SimpleNamespace(x=cx - sh_half * 1.6, y=cy + 0.05, z=0.0, visibility=0.95, presence=0.95)
    lms[16] = SimpleNamespace(x=cx + sh_half * 1.6, y=cy + 0.05, z=0.0, visibility=0.95, presence=0.95)
    # Hips (23, 24), Knees (25, 26), Ankles (27, 28)
    lms[23] = SimpleNamespace(x=cx - sh_half * 0.7, y=cy + 0.08, z=0.0, visibility=0.95, presence=0.95)
    lms[24] = SimpleNamespace(x=cx + sh_half * 0.7, y=cy + 0.08, z=0.0, visibility=0.95, presence=0.95)
    lms[25] = SimpleNamespace(x=cx - sh_half * 0.7, y=cy + 0.24, z=0.0, visibility=0.95, presence=0.95)
    lms[26] = SimpleNamespace(x=cx + sh_half * 0.7, y=cy + 0.24, z=0.0, visibility=0.95, presence=0.95)
    lms[27] = SimpleNamespace(x=cx - sh_half * 0.7, y=cy + 0.38, z=0.0, visibility=0.95, presence=0.95)
    lms[28] = SimpleNamespace(x=cx + sh_half * 0.7, y=cy + 0.38, z=0.0, visibility=0.95, presence=0.95)
    return lms


def _make_world_landmarks():
    """Builds 33 plausible metric world landmarks (in meters, standing ~1.7m tall)."""
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    lms[0] = SimpleNamespace(x=0.0, y=-0.65, z=-0.05, visibility=0.95, presence=0.95)
    lms[11] = SimpleNamespace(x=-0.18, y=-0.42, z=0.0, visibility=0.95, presence=0.95)
    lms[12] = SimpleNamespace(x=0.18, y=-0.42, z=0.0, visibility=0.95, presence=0.95)
    lms[13] = SimpleNamespace(x=-0.30, y=-0.18, z=0.0, visibility=0.95, presence=0.95)
    lms[14] = SimpleNamespace(x=0.30, y=-0.18, z=0.0, visibility=0.95, presence=0.95)
    lms[15] = SimpleNamespace(x=-0.38, y=0.05, z=0.0, visibility=0.95, presence=0.95)
    lms[16] = SimpleNamespace(x=0.38, y=0.05, z=0.0, visibility=0.95, presence=0.95)
    lms[23] = SimpleNamespace(x=-0.12, y=0.0, z=0.0, visibility=0.95, presence=0.95)
    lms[24] = SimpleNamespace(x=0.12, y=0.0, z=0.0, visibility=0.95, presence=0.95)
    lms[25] = SimpleNamespace(x=-0.12, y=0.42, z=0.0, visibility=0.95, presence=0.95)
    lms[26] = SimpleNamespace(x=0.12, y=0.42, z=0.0, visibility=0.95, presence=0.95)
    lms[27] = SimpleNamespace(x=-0.12, y=0.82, z=0.0, visibility=0.95, presence=0.95)
    lms[28] = SimpleNamespace(x=0.12, y=0.82, z=0.0, visibility=0.95, presence=0.95)
    return lms


class _Mock4PBackend:
    name = "mock_4p_checkerboard"
    supports_bgr_crops = True

    def __init__(self, centers_x: list[float]) -> None:
        self.centers_x = list(centers_x)
        self.full_calls = 0
        self.crop_calls = 0
        self.seen_slot_batches: list[list[int]] = []

    def detect_video(self, image_rgb, timestamp_ms):
        self.full_calls += 1
        wlm = _make_world_landmarks()
        return [
            RawPoseDetection(
                world_landmarks=wlm,
                norm_landmarks=_make_person_landmarks(cx),
                segmentation_mask=None,
            )
            for cx in self.centers_x
        ]

    def detect_video_crops(
        self,
        image_rgb,
        timestamp_ms,
        crop_boxes,
        *,
        max_crop_w=256,
        src_is_bgr=False,
        slot_indices=None,
    ):
        self.crop_calls += 1
        eff_idx = list(slot_indices) if slot_indices is not None else list(range(len(crop_boxes)))
        self.seen_slot_batches.append(eff_idx)
        wlm = _make_world_landmarks()
        out = []
        for _s_idx, box in zip(eff_idx, crop_boxes, strict=False):
            # Return landmarks centered at 0.5 inside the crop so remapping lands back on the player
            det = RawPoseDetection(
                world_landmarks=wlm,
                norm_landmarks=_make_person_landmarks(0.50, 0.50, sh_half=0.15),
                segmentation_mask=None,
            )
            out.append((det, box))
        return out

    def close(self) -> None:
        pass


class TestPhase2FourPlayerEngine(unittest.TestCase):
    def test_hungarian_linear_assignment_4x4_4x6_and_6x4(self):
        # 4x4 with clear diagonal permutation optimal cost
        mat_4x4 = [
            [9.0, 1.0, 8.0, 7.0],
            [8.0, 7.0, 0.5, 9.0],
            [0.2, 6.0, 7.0, 8.0],
            [7.0, 8.0, 6.0, 0.4],
        ]
        pairs = _solve_linear_assignment(mat_4x4)
        self.assertEqual(pairs, [(0, 1), (1, 2), (2, 0), (3, 3)])

        # 4x6 rectangular (4 slots, 6 detections with 2 noise outliers)
        mat_4x6 = [
            [5.0, 0.1, 4.0, 9.0, 8.0, 7.0],
            [6.0, 5.0, 8.0, 0.2, 9.0, 7.0],
            [7.0, 8.0, 9.0, 5.0, 6.0, 0.3],
            [0.4, 9.0, 8.0, 7.0, 6.0, 5.0],
        ]
        pairs_4x6 = _solve_linear_assignment(mat_4x6)
        self.assertEqual(pairs_4x6, [(0, 1), (1, 3), (2, 5), (3, 0)])

        # 6x4 rectangular (transposed case: more rows than cols)
        mat_6x4 = [[mat_4x6[r][c] for r in range(4)] for c in range(6)]
        pairs_6x4 = _solve_linear_assignment(mat_6x4)
        self.assertEqual(len(pairs_6x4), 4)
        self.assertEqual(set(pairs_6x4), {(1, 0), (3, 1), (5, 2), (0, 3)})

    def test_4p_associator_per_slot_crowded_isolation(self):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        slots = [PlayerSlotState(slot_index=i) for i in range(4)]
        assoc = MultiPlayerAssociator(max_players=4)

        # Frame 1: 4 well-separated dancers across the frame -> none crowded
        dets_open = [_make_person_landmarks(cx) for cx in (0.14, 0.38, 0.62, 0.86)]
        asgn1, any_c1 = assoc.match(slots, dets_open, frame, dt=0.016, now=1.0)
        self.assertEqual(len(asgn1), 4)
        self.assertFalse(any_c1)
        self.assertEqual(assoc.last_crowded_slots, [False, False, False, False])

        # Frame 2: P1 and P2 move close together on the left, while P3 and P4 stay well-separated on the right
        dets_left_crowd = [_make_person_landmarks(cx) for cx in (0.20, 0.28, 0.62, 0.86)]
        asgn2, any_c2 = assoc.match(slots, dets_left_crowd, frame, dt=0.016, now=1.016)
        self.assertEqual(len(asgn2), 4)
        self.assertTrue(any_c2)
        self.assertEqual(assoc.last_crowded_slots, [True, True, False, False])

    def test_4p_checkerboard_2_plus_2_staggered_tracking_and_auto_geometric(self):
        centers = [0.14, 0.38, 0.62, 0.86]
        backend = _Mock4PBackend(centers)
        tracker = SkalitzTracker(
            max_players=4,
            backend=backend,
            # all 4 appear together on frame 1; game admission (tested in test_game_admission.py) is off here
            cfg={"segmentation_mode": "fast", "auto_geometric_3p4p": True, "_target_fps": 60.0,
                 "game_admission_enabled": False},
        )
        try:
            self.assertEqual(tracker.max_players, 4)
            # Elastic 4P: nobody in view yet, so the 1P/2P silhouette mode still applies
            self.assertEqual(tracker._effective_segmentation_mode(), "fast")

            frame = np.full((480, 800, 3), 100, dtype=np.uint8)
            # Frame 1: full-frame acquisition locks all 4 players
            res0 = tracker.process_frame_multi(frame)
            self.assertEqual(res0.tracked_mask, 0b1111)
            self.assertEqual(backend.full_calls, 1)
            self.assertEqual(tracker._effective_segmentation_mode(), "geometric")

            # Next 4 frames: Checkerboard 2+2 alternates [0, 1] and [2, 3] while keeping ALL 4P tracked!
            for _ in range(4):
                res = tracker.process_frame_multi(frame)
                self.assertEqual(res.tracked_mask, 0b1111)
                self.assertEqual(len([p for p in res.players if p is not None and p.tracked]), 4)

            self.assertGreaterEqual(tracker.frames_checkerboard_4p, 4)
            # Fair share: 2 crops per frame and every player inferred equally often (2 of every 4 frames)
            batches = backend.seen_slot_batches[-4:]
            self.assertTrue(all(len(b) == 2 for b in batches), batches)
            per_slot = [sum(s in b for b in batches) for s in range(4)]
            self.assertEqual(per_slot, [2, 2, 2, 2], batches)
            # No extra full-frame discovery calls needed once all 4P are locked
            self.assertEqual(backend.full_calls, 1)
        finally:
            tracker.close()

    def test_static_background_rejector_protects_standing_4p_teammates_but_drops_5th_ghost(self):
        rej = StaticBackgroundRejector({"static_ghost_filter_enabled": True, "static_ghost_lock_s": 1.0})
        wlm = _make_world_landmarks()
        t = 10.0
        for step in range(25):
            # P1 moves actively; P2, P3, P4 stand still waiting for their verse; 5th candidate is a frozen TV ghost
            p1_cx = 0.15 + 0.04 * np.sin(step * 0.4)
            cands = [
                (1.00, (wlm, _make_person_landmarks(p1_cx), None)),
                (0.95, (wlm, _make_person_landmarks(0.38), None)),
                (0.90, (wlm, _make_person_landmarks(0.62), None)),
                (0.85, (wlm, _make_person_landmarks(0.82), None)),
                (0.70, (wlm, _make_person_landmarks(0.93), None)),  # 5th extra static ghost
            ]
            kept, suppressed = rej.filter_candidates(cands, max_players=4, now_ts=t + step * 0.1)

        # All 4 real players (idx 0..3) survive; 5th frozen ghost (idx 4 >= max_players) is suppressed!
        self.assertEqual(len(kept), 4)
        self.assertEqual(suppressed, 1)

    def test_optional_lite_crop_model_resolver_preserves_legacy_normalize_contract(self):
        # Legacy 1P/2P contract MUST remain intact
        self.assertEqual(ModelManager.normalize_variant("lite"), "full")
        # Bundled models/pose_landmarker_lite.task must resolve cleanly with valid SHA-256
        found = ModelManager.resolve_optional_lite_crop_model()
        self.assertIsNotNone(found)
        self.assertTrue(found.name == "pose_landmarker_lite.task")
        # Missing directory must return None cleanly without raising
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(ModelManager.resolve_optional_lite_crop_model(base_dir=Path(tmp)))


if __name__ == "__main__":
    unittest.main()


class TestGeometricSilhouetteIn3P4P(unittest.TestCase):
    def test_3p_4p_use_the_geometric_silhouette_even_with_accurate(self):
        for players, cfg, expected in (
            (4, {"segmentation_mode": "accurate"}, "geometric"),
            (3, {"segmentation_mode": "accurate"}, "geometric"),
            (2, {"segmentation_mode": "accurate"}, "accurate"),
            (4, {"segmentation_mode": "accurate", "auto_geometric_3p4p": False}, "accurate"),
        ):
            xs = [0.2, 0.4, 0.6, 0.8][:players]
            tracker = SkalitzTracker(max_players=players, backend=_Mock4PBackend(xs), cfg=dict(cfg, _target_fps=60.0))
            try:
                # Elastic: until 3+ dancers are in view the 1P/2P silhouette is kept
                self.assertEqual(tracker._effective_segmentation_mode(), "accurate", (players, cfg))
                tracker.process_frame_multi(np.full((480, 640, 3), 120, dtype=np.uint8))
                self.assertEqual(len(tracker._tracked_slot_indices()), players)
                self.assertEqual(tracker._effective_segmentation_mode(), expected, (players, cfg))
            finally:
                tracker.close()
