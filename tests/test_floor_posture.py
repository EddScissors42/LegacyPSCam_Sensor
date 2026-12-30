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
        bc = _learned()
        bc.note_absence()
        self.assertTrue(_switches(bc, _pose(k=0.75)))

    def test_no_switch_without_an_absence_or_after_the_same_dancer_was_recognized(self):
        bc = _learned()
        self.assertFalse(_switches(bc, _pose(k=0.75)), "never left the picture")
        bc = _learned()
        bc.note_absence()
        self.assertFalse(_switches(bc, _pose()))
        self.assertFalse(_switches(bc, _pose(k=0.75)), "recognized after coming back")

    def test_the_same_dancer_crouching_or_bent_over_is_not(self):
        for name, pose in (
            ("crouch", _pose(crouch=0.40, lean=0.0)),
            ("bent over", _pose(lean=0.30)),
            ("crouch with a short-looking torso", _pose(k=0.75, crouch=0.40)),
        ):
            with self.subTest(name):
                bc = _learned()
                bc.note_absence()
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


def _horizontal_floor_pose(cx: float = 0.50, cy: float = 0.78, sh_w: float = 0.05, facing_down: bool = False):
    """Realistic plank / side-lying / rolling dancer on the floor (horizontal torso, low aspect ratio)."""
    from types import SimpleNamespace

    def _lm(x, y, vis=0.80):
        return SimpleNamespace(x=x, y=y, z=0.0, visibility=vis, presence=vis)

    pts = [_lm(cx, cy, vis=0.05) for _ in range(33)]
    # Horizontal body stretched along X (~0.52 wide x ~0.10 tall -> ~0.12 aspect on 1280x800)
    pts[0] = _lm(cx - 0.24, cy - (0.01 if not facing_down else -0.02), vis=0.35 if facing_down else 0.72)  # Nose
    pts[11] = _lm(cx - 0.14, cy - 0.02, vis=0.78)                         # Left shoulder
    pts[12] = _lm(cx - 0.14 + sh_w, cy + 0.02, vis=0.62)                  # Right shoulder (foreshortened sideways)
    pts[13] = _lm(cx - 0.10, cy + 0.05, vis=0.65)                         # Left elbow
    pts[14] = _lm(cx - 0.06, cy + 0.04, vis=0.58)                         # Right elbow
    pts[15] = _lm(cx - 0.04, cy + 0.07, vis=0.55)                         # Left wrist
    pts[16] = _lm(cx + 0.00, cy + 0.06, vis=0.52)                         # Right wrist
    pts[23] = _lm(cx + 0.08, cy - 0.02, vis=0.74)                         # Left hip
    pts[24] = _lm(cx + 0.10, cy + 0.02, vis=0.68)                         # Right hip
    pts[25] = _lm(cx + 0.20, cy + 0.00, vis=0.64)                         # Left knee
    pts[26] = _lm(cx + 0.22, cy + 0.03, vis=0.58)                         # Right knee
    pts[27] = _lm(cx + 0.30, cy + 0.02, vis=0.55)                         # Left ankle
    pts[28] = _lm(cx + 0.31, cy + 0.04, vis=0.50)                         # Right ankle
    return pts


def _standing_pose(cx: float = 0.50, cy: float = 0.44, sh_w: float = 0.18):
    from types import SimpleNamespace

    def _lm(x, y, vis=0.92):
        return SimpleNamespace(x=x, y=y, z=0.0, visibility=vis, presence=vis)

    pts = [_lm(cx, cy, vis=0.90) for _ in range(33)]
    pts[0] = _lm(cx, cy - 0.22)
    pts[11] = _lm(cx - sh_w * 0.5, cy - 0.12)
    pts[12] = _lm(cx + sh_w * 0.5, cy - 0.12)
    pts[13] = _lm(cx - sh_w * 0.7, cy + 0.02)
    pts[14] = _lm(cx + sh_w * 0.7, cy + 0.02)
    pts[15] = _lm(cx - sh_w * 0.8, cy + 0.14)
    pts[16] = _lm(cx + sh_w * 0.8, cy + 0.14)
    pts[23] = _lm(cx - sh_w * 0.38, cy + 0.12)
    pts[24] = _lm(cx + sh_w * 0.38, cy + 0.12)
    pts[25] = _lm(cx - sh_w * 0.38, cy + 0.28)
    pts[26] = _lm(cx + sh_w * 0.38, cy + 0.28)
    pts[27] = _lm(cx - sh_w * 0.38, cy + 0.42)
    pts[28] = _lm(cx + sh_w * 0.38, cy + 0.42)
    return pts


class TestFloorMoveArmorAndDanceLock(unittest.TestCase):
    """Floor moves (lying down, planks, rolls, rapid drops) must stay tracked and locked across 1P & 4P."""

    def test_horizontal_floor_pose_passes_tracking_gate_on_ps4_and_webcam(self):
        from skalitz.vision.player_reid import explain_plausibility_rejection, is_plausible_human_dancer

        for facing_down in (False, True):
            pose = _horizontal_floor_pose(facing_down=facing_down)
            for w, h in ((1280, 800), (640, 480)):
                ok, _ = is_plausible_human_dancer(pose, w=w, h=h, acquiring=False)
                self.assertTrue(
                    ok,
                    f"Horizontal floor pose (facing_down={facing_down}, {w}x{h}) rejected: "
                    f"{explain_plausibility_rejection(pose, w=w, h=h, acquiring=False)}",
                )
            # Empty-room acquisition gate remains strict against lying objects / clutter
            ok_acq, _ = is_plausible_human_dancer(pose, w=1280, h=800, acquiring=True)
            self.assertFalse(ok_acq)

    def test_dance_lock_accepts_floor_drop_side_roll_and_disables_roi_darkening(self):
        import numpy as np
        from skalitz.vision.person_lock import DancerIdentityLock

        lock = DancerIdentityLock()
        scene = np.full((400, 640, 3), (35, 35, 35), dtype=np.uint8)
        # Blue shirt while standing at center; brown floor across bottom half
        scene[100:240, 240:400] = (235, 175, 25)
        scene[260:400, :] = (40, 95, 150)

        stand = _standing_pose(0.50, 0.44, sh_w=0.18)
        for _ in range(6):
            self.assertTrue(lock.validate_candidate(scene, stand, dt=1 / 30))
        saved_hist = lock.ref_hist.copy()
        saved_sh_w = lock.locked_sh_w

        # Rapid drop to floor + sideways foreshortened shoulders (sh_w=0.04) + lateral roll (+0.26 X)
        floor_roll = _horizontal_floor_pose(cx=0.74, cy=0.80, sh_w=0.04, facing_down=True)
        self.assertTrue(lock.validate_candidate(scene, floor_roll, dt=1 / 30))
        self.assertTrue(lock._locked_in_floor)
        # Shirt color memory & upright shoulder width must NOT be polluted by floor pixels / sideways pose
        np.testing.assert_allclose(lock.ref_hist, saved_hist, atol=1e-6)
        self.assertAlmostEqual(lock.locked_sh_w, saved_sh_w, places=6)

        # Peripheral ROI darkening must automatically bypass while on the floor
        buf = np.full((400, 640, 3), 200, dtype=np.uint8)
        lock.apply_roi_focus(buf)
        self.assertEqual(int(buf[320, 5, 0]), 200)
        self.assertEqual(int(buf[320, 634, 0]), 200)

    def test_floor_coasting_damps_downward_drop_and_bridges_900ms(self):
        from skalitz.vision.person_lock import InertialCoastingFilter

        flt = InertialCoastingFilter()
        j3d_0 = [(0.0, 0.45, 2.2, 0.95)] * 25
        j3d_1 = [(0.0, 0.35, 2.2, 0.95)] * 25
        j2d_0 = [(320, 340, 0.95)] * 25
        j2d_1 = [(320, 390, 0.95)] * 25  # fast downward drop near bottom of 480p frame
        flt.record_valid_frame(j3d_0, j2d_0, None, dt=1 / 30)
        flt.record_valid_frame(j3d_1, j2d_1, None, dt=1 / 30)

        # Coast for 800 ms (> old 650 ms limit, <= new 900 ms FLOOR_COAST_MS)
        for _ in range(24):
            ok, c3, c2, _ = flt.coast(dt=1 / 30, frame_w=640, frame_h=480)
            self.assertTrue(ok)
            self.assertLessEqual(c2[1][1], 476, "Floor coasting must not push spine off the bottom border")

    def test_anisotropic_warm_reacquire_works_in_1p_and_4p_and_bypasses_entry_confirm(self):
        import numpy as np
        from skalitz.engine.tracker import SkalitzTracker
        from skalitz.types import RawPoseDetection

        class _StubBackend:
            def __init__(self):
                self.dets = []

            def detect_video(self, *_a, **_k):
                return list(self.dets)

            def close(self):
                pass

        # 4P elastic (PS4 Camera): dancer standing at y=0.32 drops to floor at y=0.80 and blinks
        tr4 = SkalitzTracker(backend=_StubBackend(), max_players=4, cfg={"stereo_mode": "disabled"})
        tr4._remember_warm_anchor(_standing_pose(0.50, 0.44), 100.0, slot_idx=0)
        anchors = tr4._warm_reacquire_anchors_mp(101.0)
        self.assertIsNotNone(anchors)
        floor_lm = _horizontal_floor_pose(cx=0.54, cy=0.80, sh_w=0.05, facing_down=True)
        det = RawPoseDetection(world_landmarks=[(0.0, 0.0, 0.0)] * 33, norm_landmarks=floor_lm, segmentation_mask=None)
        strict, _, _, _ = tr4._extract_valid_candidates([det], 1280, 800, acquiring=True)
        self.assertEqual(strict, [])
        warm, _, _, _ = tr4._extract_valid_candidates([det], 1280, 800, acquiring=True, warm_anchor=anchors)
        self.assertEqual(len(warm), 1, "4P warm re-acquire must recover a dancer who dropped to the floor")

        # 1P webcam: warm re-acquire reconnects on frame 1 even with entry_confirm_frames=4
        be1 = _StubBackend()
        tr1 = SkalitzTracker(
            backend=be1,
            max_players=1,
            cfg={"stereo_mode": "disabled", "entry_confirm_frames": 4, "dancer_lock_enabled": True},
        )
        tr1._remember_warm_anchor(_standing_pose(0.50, 0.44), 100.0, slot_idx=0)
        world_lm = _standing_pose(0.50, 0.44)
        det1 = RawPoseDetection(world_landmarks=world_lm, norm_landmarks=floor_lm, segmentation_mask=None)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = tr1._finalize_detections(
            result=[det1],
            frame_bgr=frame,
            frame_left=None,
            sample_bgr=frame,
            primary_eye="right",
            w=640,
            h=480,
            roi_box=None,
            dt_infer=1 / 30,
            now_perf=101.0,
            capture_ts=None,
            t_infer_start=101.0,
            is_acquiring_empty_room=True,
        )
        self.assertTrue(res.any_tracked, "1P warm re-acquire on floor must reconnect on the 1st frame")

    def test_multi_player_associator_keeps_p1_in_slot_0_on_rapid_floor_drop(self):
        import numpy as np
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.vision.player_reid import MultiPlayerAssociator

        assoc = MultiPlayerAssociator()
        slots = [PlayerSlotState(0), PlayerSlotState(1)]
        frame = np.full((240, 320, 3), (40, 40, 40), dtype=np.uint8)
        frame[40:140, 120:200] = (230, 170, 30)   # standing shirt
        frame[160:240, :] = (30, 80, 140)         # floor color

        for k in range(4):
            assign, _ = assoc.match(slots, [_standing_pose(0.50, 0.42)], frame, dt=1 / 30, now=10.0 + k / 30)
            self.assertEqual(assign, {0: 0})

        # Rapid vertical drop straight to the floor (dy ~ 0.40 + different background color)
        assign_floor, _ = assoc.match(
            slots,
            [_horizontal_floor_pose(cx=0.52, cy=0.82, sh_w=0.05)],
            frame,
            dt=1 / 30,
            now=10.20,
        )
        self.assertEqual(assign_floor, {0: 0}, "Rapid drop to floor must stay in P1 slot instead of spawning P2")
