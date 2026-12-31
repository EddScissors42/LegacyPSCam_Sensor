"""
Phase 5 Unit Tests — Skalitz Tracking Engine upgrades:
  1. Async StereoSGBM background worker (non-blocking 60 FPS + clean shutdown)
  2. Durango JDB2 real palm roll quaternions & HandState (Open/Closed/Lasso/Unknown)
  3. Universal capture_ts phase-lead at 30 FPS (smooth lead, zero reversal overshoot)
  4. StaticBackgroundRejector (anti-TV/reflection ghost filter + exclusion zones + solo P1 protection)
  5. Fixed room calibration memory (ConfigManager sanitization, seeding & auto-readaptation on camera move)
  6. Offline kinematic regression suite & CSV telemetry replay
"""

from __future__ import annotations

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from skalitz.overlay import (
    COLOR_BONE_INFERRED,
    COLOR_BONE_TRACKED,
    COLOR_JOINT_TRACKED,
    COLOR_P1_SILHOUETTE,
    COLOR_P2_SILHOUETTE,
    INFERRED_MIN_CONF,
    TRACKED_MIN_CONF,
    TrackingOverlay,
)


class _LM:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 0.95, presence: float = 0.95):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence


def _make_norm_lm(cx: float = 0.5, cy: float = 0.5, bw: float = 0.16, bh: float = 0.36, wrist_dx: float = 0.0):
    lms = [_LM(cx, cy - bh * 0.6) for _ in range(33)]
    lms[11] = _LM(cx - bw * 0.5, cy - bh * 0.5)  # LEFT_SHOULDER
    lms[12] = _LM(cx + bw * 0.5, cy - bh * 0.5)  # RIGHT_SHOULDER
    lms[15] = _LM(cx - bw * 0.65 + wrist_dx, cy)  # LEFT_WRIST
    lms[16] = _LM(cx + bw * 0.65 + wrist_dx, cy)  # RIGHT_WRIST
    lms[23] = _LM(cx - bw * 0.35, cy + bh * 0.5)  # LEFT_HIP
    lms[24] = _LM(cx + bw * 0.35, cy + bh * 0.5)  # RIGHT_HIP
    lms[27] = _LM(cx - bw * 0.30, min(0.96, cy + bh * 1.1))  # LEFT_ANKLE
    lms[28] = _LM(cx + bw * 0.30, min(0.96, cy + bh * 1.1))  # RIGHT_ANKLE
    return lms


def _make_world_and_norm_hand(idx_vec, pnk_vec, th_vec, vis: float = 0.95):
    """Builds 33 world & norm landmarks with controlled right/left hand vectors from wrist."""
    world = [_LM(0.0, 0.0, 0.0) for _ in range(33)]
    norm = [_LM(0.5, 0.5, 0.0, vis, vis) for _ in range(33)]
    # Left wrist=15, pinky=17, index=19, thumb=21
    world[15] = _LM(0.25, 0.0, 0.0)
    world[19] = _LM(0.25 + idx_vec[0], idx_vec[1], idx_vec[2])
    world[17] = _LM(0.25 + pnk_vec[0], pnk_vec[1], pnk_vec[2])
    world[21] = _LM(0.25 + th_vec[0], th_vec[1], th_vec[2])
    # Right wrist=16, pinky=18, index=20, thumb=22
    world[16] = _LM(-0.25, 0.0, 0.0)
    world[20] = _LM(-0.25 - idx_vec[0], idx_vec[1], idx_vec[2])
    world[18] = _LM(-0.25 - pnk_vec[0], pnk_vec[1], pnk_vec[2])
    world[22] = _LM(-0.25 - th_vec[0], th_vec[1], th_vec[2])
    return world, norm


def _make_neutral_j25():
    from sensor.telemetry_benchmark import _make_kinematic_pose

    return _make_kinematic_pose(0.28, 1.00, 1.88)


class TestAsyncSGBMWorker(unittest.TestCase):
    def test_async_sgbm_worker_offloads_refreshes_and_closes_cleanly(self):
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        try:
            rng = np.random.default_rng(7)
            tex = rng.integers(0, 255, size=(200, 320, 3), dtype=np.uint8)
            # Cold first call populates cache immediately
            bg1 = eng.compute_confirmed_background_mask_cached(tex, tex, player_z_m=2.0, cadence=1, async_mode=True)
            self.assertIsNotNone(bg1)
            self.assertEqual(bg1.shape, (240, 320))
            self.assertEqual(eng._bg_worker_completed, 0)

            # Steady-state refresh runs on dedicated async daemon worker
            bg2 = eng.compute_confirmed_background_mask_cached(tex, tex, player_z_m=2.1, cadence=1, async_mode=True)
            self.assertIsNotNone(bg2)
            self.assertTrue(eng.wait_bg_worker(timeout=2.0))
            self.assertGreaterEqual(eng._bg_worker_completed, 1)
            self.assertIsNotNone(eng._bg_worker_thread)
            self.assertTrue(eng._bg_worker_thread.is_alive())
        finally:
            eng.close()

        self.assertIsNone(eng._bg_worker_thread)


class TestDurangoPalmRollAndHandState(unittest.TestCase):
    def test_palm_roll_rotates_hand_quaternion(self):
        from skalitz.engine.player_slot import build_durango_body25

        j25 = _make_neutral_j25()
        # Flat palm facing forward vs palm rolled 90 deg around forearm axis
        w_flat, n_flat = _make_world_and_norm_hand(
            idx_vec=(0.03, 0.12, 0.0),
            pnk_vec=(-0.04, 0.11, 0.0),
            th_vec=(0.06, 0.05, 0.0),
        )
        w_roll, n_roll = _make_world_and_norm_hand(
            idx_vec=(0.0, 0.12, 0.04),
            pnk_vec=(0.0, 0.11, -0.04),
            th_vec=(0.0, 0.05, 0.06),
        )
        b_flat = build_durango_body25(j25, world_lm=w_flat, norm_lm=n_flat, scale=1.0)
        b_roll = build_durango_body25(j25, world_lm=w_roll, norm_lm=n_roll, scale=1.0)

        q1 = b_flat["orientations"][11]
        q2 = b_roll["orientations"][11]
        # Both must be unit quaternions and differ substantially due to real palm roll
        self.assertAlmostEqual(sum(c * c for c in q1), 1.0, places=4)
        self.assertAlmostEqual(sum(c * c for c in q2), 1.0, places=4)
        dot = abs(sum(a * b for a, b in zip(q1, q2, strict=False)))
        angle_deg = math.degrees(2.0 * math.acos(min(1.0, dot)))
        self.assertGreater(angle_deg, 30.0, f"Expected substantial palm roll change, got {angle_deg:.1f} deg")

    def test_hand_state_open_closed_lasso_and_unknown(self):
        from skalitz.engine.player_slot import build_durango_body25

        j25 = _make_neutral_j25()
        # Open (long index & pinky)
        w_open, n_open = _make_world_and_norm_hand((0.03, 0.12, 0.0), (-0.03, 0.11, 0.0), (0.06, 0.05, 0.0))
        b_open = build_durango_body25(j25, world_lm=w_open, norm_lm=n_open, scale=1.0)
        self.assertEqual(b_open["hand_right_state"], 2)
        self.assertEqual(b_open["hand_right_conf"], 1)

        # Closed fist (compact index & pinky < 8.5 cm)
        w_closed, n_closed = _make_world_and_norm_hand((0.02, 0.055, 0.0), (-0.02, 0.05, 0.0), (0.03, 0.03, 0.0))
        b_closed = build_durango_body25(j25, world_lm=w_closed, norm_lm=n_closed, scale=1.0)
        self.assertEqual(b_closed["hand_right_state"], 3)

        # Lasso (extended index >= 10.5cm, curled pinky < 72% of index)
        w_lasso, n_lasso = _make_world_and_norm_hand((0.02, 0.13, 0.0), (-0.02, 0.06, 0.0), (0.04, 0.04, 0.0))
        b_lasso = build_durango_body25(j25, world_lm=w_lasso, norm_lm=n_lasso, scale=1.0)
        self.assertEqual(b_lasso["hand_right_state"], 4)

        # Occluded fingers -> Unknown (0), Low confidence (0)
        w_occ, n_occ = _make_world_and_norm_hand((0.02, 0.12, 0.0), (-0.02, 0.11, 0.0), (0.04, 0.04, 0.0), vis=0.10)
        b_occ = build_durango_body25(j25, world_lm=w_occ, norm_lm=n_occ, scale=1.0)
        self.assertEqual(b_occ["hand_right_state"], 0)
        self.assertEqual(b_occ["hand_right_conf"], 0)


class TestUniversalPhaseLead(unittest.TestCase):
    def test_30fps_universal_phase_lead_advances_smooth_ramp_without_stop_overshoot(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother
        from sensor.telemetry_benchmark import _make_kinematic_pose

        dt = 1.0 / 30.0
        sm_base = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)
        sm_univ = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, latency_lead_ms=0.0)

        out_base = []
        out_univ = []
        # 10 frames settle + 25 frames coherent 0.9 m/s sweep + 20 frames dead stop
        for k in range(55):
            if k < 10:
                x = 0.25
            elif k < 35:
                x = 0.25 + (k - 10) * dt * 0.90
            else:
                x = 0.25 + 25 * dt * 0.90
            p = _make_kinematic_pose(x, 1.20, 1.85)
            out_base.append(sm_base.apply(p, dt=dt)[11][0])
            out_univ.append(sm_univ.apply(p, dt=dt, measured_latency_ms=20.0)[11][0])

        # High-FPS lead stays 0 at 30 FPS (backwards-compatible), universal lead is active
        self.assertAlmostEqual(sm_univ._last_effective_lead_sec, 0.0, delta=1e-6)
        self.assertGreater(sm_univ._last_universal_lead_sec, 0.004)
        # During coherent mid-sweep (frame 28), universal lead should reduce phase lag vs base
        self.assertGreater(out_univ[28], out_base[28] + 0.002)
        # After dead stop (frames 35..54), stop overshoot must remain tightly bounded (< 20 mm)
        target_end = 0.25 + 25 * dt * 0.90
        overshoot_mm = max(0.0, max(out_univ[35:]) - target_end) * 1000.0
        self.assertLess(overshoot_mm, 20.0, f"Unexpected stop overshoot: {overshoot_mm:.2f} mm")


class TestStaticBackgroundRejector(unittest.TestCase):
    def test_suppresses_frozen_secondary_ghost_but_never_drops_sole_p1(self):
        from skalitz.vision.player_reid import StaticBackgroundRejector

        rej = StaticBackgroundRejector({"static_ghost_filter_enabled": True, "static_ghost_lock_s": 1.5})

        # 1. Moving P1 (idx=0) + completely frozen background TV ghost (idx=1) over 2.2 seconds
        suppressed_total = 0
        last_kept = []
        for k in range(30):
            t = k * 0.08
            p1_lm = _make_norm_lm(cx=0.40 + 0.06 * math.sin(k * 0.5), cy=0.52, wrist_dx=0.05 * math.cos(k * 0.7))
            tv_lm = _make_norm_lm(cx=0.82, cy=0.38, bw=0.10, bh=0.24, wrist_dx=0.0)
            cands = [(4.0, (None, p1_lm, None)), (2.0, (None, tv_lm, None))]
            last_kept, sup = rej.filter_candidates(cands, now_ts=t, max_players=2)
            suppressed_total += sup

        self.assertGreater(suppressed_total, 0, "Frozen secondary TV ghost should be suppressed")
        self.assertEqual(len(last_kept), 1, "Only the real moving P1 should survive after ghost lock")

        # 2. Solo P1 standing completely still in menu for 5 seconds must NEVER be dropped
        rej.reset()
        for k in range(40):
            t = 10.0 + k * 0.15
            still_p1 = _make_norm_lm(cx=0.50, cy=0.50, wrist_dx=0.0)
            kept, sup = rej.filter_candidates([(3.5, (None, still_p1, None))], now_ts=t, max_players=1)
            self.assertEqual(len(kept), 1)
            self.assertEqual(sup, 0)

    def test_exclusion_zones_reject_immediately(self):
        from skalitz.vision.player_reid import StaticBackgroundRejector

        rej = StaticBackgroundRejector({
            "static_ghost_filter_enabled": True,
            "exclusion_zones": [[0.75, 0.0, 1.0, 0.60]],
        })
        p1_lm = _make_norm_lm(cx=0.45, cy=0.50)
        tv_lm = _make_norm_lm(cx=0.88, cy=0.35)
        kept, sup = rej.filter_candidates([(4.0, (None, p1_lm, None)), (3.0, (None, tv_lm, None))], now_ts=1.0)
        self.assertEqual(sup, 1)
        self.assertEqual(len(kept), 1)

    def test_2p_two_standing_players_never_alternately_suppress_each_other(self):
        """Regression: two standing players in 2P mode must never drop each other when scores fluctuate."""
        from skalitz.vision.player_reid import StaticBackgroundRejector

        rej = StaticBackgroundRejector({"static_ghost_filter_enabled": True, "static_ghost_lock_s": 1.5})
        for k in range(45):
            t = k * 0.10
            p1_lm = _make_norm_lm(cx=0.32, cy=0.52, wrist_dx=0.0)
            p2_lm = _make_norm_lm(cx=0.68, cy=0.52, wrist_dx=0.0)
            # Alternate which dancer has the higher MediaPipe plausibility score
            if k % 2 == 0:
                cands = [(4.1, (None, p1_lm, None)), (4.0, (None, p2_lm, None))]
            else:
                cands = [(4.1, (None, p2_lm, None)), (4.0, (None, p1_lm, None))]
            kept, sup = rej.filter_candidates(cands, now_ts=t, max_players=2)
            self.assertEqual(sup, 0, f"Standing 2P dancer must not be suppressed on tick {k}")
            self.assertEqual(len(kept), 2, f"Both standing 2P dancers must remain tracked on tick {k}")

    def test_2p_single_detection_never_stolen_by_inactive_distant_slot(self):
        """Regression: an inactive/dropped distant slot with similar clothing must not steal an active slot's detection."""
        from skalitz.vision.player_reid import MultiPlayerAssociator
        from skalitz.engine.player_slot import PlayerSlotState

        slots = [PlayerSlotState(slot_index=0), PlayerSlotState(slot_index=1)]
        assoc = MultiPlayerAssociator(max_players=2)
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)  # identical uniform clothing

        p1_lm = _make_norm_lm(cx=0.28, cy=0.52)
        p2_lm = _make_norm_lm(cx=0.74, cy=0.52)

        # Enroll both players cleanly
        for k in range(5):
            asgn, _ = assoc.match(slots, [p1_lm, p2_lm], frame, dt=1.0 / 30.0, now=1.0 + k * 0.033)
            self.assertEqual(asgn, {0: 0, 1: 1})

        # P2 drops out and becomes inactive
        slots[1].identity_profile.mark_missing()
        self.assertTrue(slots[0].identity_profile.active)
        self.assertFalse(slots[1].identity_profile.active)

        # Single surviving detection near P1 must stay locked to Slot 0 (never ping-pong to Slot 1)
        p1_shifted = _make_norm_lm(cx=0.30, cy=0.52)
        asgn_single, _ = assoc.match(slots, [p1_shifted], frame, dt=1.0 / 30.0, now=1.5)
        self.assertEqual(asgn_single, {0: 0})


class TestFixedRoomMemory(unittest.TestCase):
    def test_config_sanitizes_room_calibration_and_exclusion_zones(self):
        from sensor.config_manager import ConfigManager

        clean = ConfigManager._sanitize_loaded_config({
            "room_calibration_cache": {
                "pscam:0": {"pitch_deg": 7.5, "floor_y_norm": 0.87, "updated_ts": 100.0},
                "bad_cam": {"pitch_deg": 99.0, "floor_y_norm": 0.12},
            },
            "exclusion_zones": [[0.8, 0.1, 0.95, 0.5], [1.5, 0.0, 2.0, 1.0], "invalid"],
        })
        self.assertIn("pscam:0", clean["room_calibration_cache"])
        self.assertNotIn("bad_cam", clean["room_calibration_cache"])
        self.assertAlmostEqual(clean["room_calibration_cache"]["pscam:0"]["pitch_deg"], 7.5, places=2)
        self.assertEqual(len(clean["exclusion_zones"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            cm = ConfigManager(config_path=Path(tmp) / "config.json")
            ok = cm.update_room_calibration("pscam:0", pitch_deg=6.25, floor_y_norm=0.89)
            self.assertTrue(ok)
            cm2 = ConfigManager(config_path=Path(tmp) / "config.json")
            cm2.load()
            entry = cm2.config["room_calibration_cache"]["pscam:0"]
            self.assertAlmostEqual(entry["pitch_deg"], 6.25, places=2)
            self.assertAlmostEqual(entry["floor_y_norm"], 0.89, places=3)

    def test_calibrator_and_body_cache_seed_and_readapt_on_camera_move(self):
        from skalitz.kinematics.body_cache import SessionBodyCache
        from skalitz.kinematics.calibration import SkeletonCalibrator

        cfg = {
            "room_memory_enabled": True,
            "_room_key": "pscam:0",
            "room_calibration_cache": {
                "pscam:0": {"pitch_deg": 10.0, "floor_y_norm": 0.90, "updated_ts": 1.0},
            },
        }
        cal = SkeletonCalibrator(cfg=cfg)
        self.assertTrue(cal._pitch_seeded_from_room)
        self.assertAlmostEqual(cal.camera_pitch_deg, 10.0, places=2)

        # Feed 12 upright level (0 deg pitch) frames -> stale 10 deg seed must auto-invalidate
        upright_0deg = _make_neutral_j25()
        # Make shoulders & ankles have identical Z (0 deg camera pitch)
        upright_0deg[20] = (0.0, -0.50, 2.00, 0.95)
        upright_0deg[0] = (0.0, 0.00, 2.00, 0.95)
        upright_0deg[3] = (0.0, -0.72, 2.00, 0.95)
        upright_0deg[4] = (-0.20, -0.50, 2.00, 0.95)
        upright_0deg[8] = (0.20, -0.50, 2.00, 0.95)
        upright_0deg[14] = (-0.10, 0.86, 2.00, 0.95)
        upright_0deg[18] = (0.10, 0.86, 2.00, 0.95)
        for _ in range(12):
            cal.observe_camera_pitch(upright_0deg)
        self.assertFalse(cal._pitch_seeded_from_room)
        self.assertLess(abs(cal.camera_pitch_deg), 2.0)

        # Started on the sofa with the legs out of view: the lean of the torso is dropped once the person stands
        cal = SkeletonCalibrator(cfg={})
        sofa = list(upright_0deg)
        sofa[20] = (0.0, -0.45, 2.25, 0.95)
        sofa[14], sofa[18] = (-0.10, 0.4, 2.0, 0.1), (0.10, 0.4, 2.0, 0.1)
        for _ in range(45):
            cal.observe_camera_pitch(sofa)
        self.assertGreater(cal.camera_pitch_deg, 15.0)
        for _ in range(45):
            cal.observe_camera_pitch(upright_0deg)
        self.assertLess(abs(cal.camera_pitch_deg), 1.0)

        # The size of a seated body is not the size of the dancer
        seated = list(upright_0deg)
        seated[14], seated[18] = (-0.10, 0.45, 2.0, 0.95), (0.10, 0.45, 2.0, 0.95)
        self.assertTrue(cal.calibrate(seated))
        self.assertNotEqual(cal.calibration_tier, "full_body")
        self.assertTrue(cal.calibrate(upright_0deg))
        self.assertEqual(cal.calibration_tier, "full_body")

        # Body cache floor seed + auto-readapt when camera moves (ankles now at 0.72 instead of 0.90)
        bc = SessionBodyCache()
        self.assertTrue(bc.seed_floor_y(0.90))
        self.assertAlmostEqual(bc.floor_y_norm, 0.90, places=3)
        moved_norm = _make_norm_lm(cx=0.5, cy=0.40, bh=0.28)
        moved_norm[27] = _LM(0.45, 0.72)
        moved_norm[28] = _LM(0.55, 0.72)
        j25 = _make_neutral_j25()
        for _ in range(12):
            bc.observe(j25, moved_norm)
        self.assertFalse(bc._floor_seeded)
        self.assertAlmostEqual(bc.floor_y_norm, 0.72, delta=0.03)


class TestOfflineKinematicRegression(unittest.TestCase):
    def test_canonical_regression_suite_passes_30_and_60_fps(self):
        from sensor.telemetry_benchmark import run_kinematic_regression_suite

        suite = run_kinematic_regression_suite(fps_list=(30.0, 60.0))
        self.assertTrue(suite["all_passed"], f"Regression failed: {suite['results']}")
        self.assertEqual(len(suite["results"]), 8)

    def test_replay_telemetry_csv_kinematics_on_temp_csv(self):
        from sensor.telemetry_benchmark import replay_telemetry_csv_kinematics

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "session_telemetry.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["timestamp_ms", "ax", "ay", "az", "speed_mps", "source", "song_name"])
                for k in range(120):
                    ts = 1000 + k * 33  # ~30.3 Hz
                    spd = 0.05 if k < 60 else 1.2
                    ax = 0.02 if k < 60 else 0.8 * math.sin(k * 0.3)
                    ay = 1.00 if k < 60 else 1.2 + 0.5 * math.cos(k * 0.3)
                    az = 0.01
                    w.writerow([ts, f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}", f"{spd:.3f}", "camera", "TestSong"])

            rep = replay_telemetry_csv_kinematics(csv_path)
            self.assertEqual(rep["sample_count"], 120)
            self.assertEqual(rep["spike_frames_over_12g"], 0)
            self.assertEqual(rep["health_grade"], "EXCELLENT")
            self.assertGreater(rep["still_fraction_pct"], 40.0)


class TestKinectV2StyleSkeletonOverlay(unittest.TestCase):
    def test_joint_and_bone_colors_follow_the_tracking_state(self):
        ov = TrackingOverlay(show_hud=True)
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        px = [
            (320, 270, 0.95),  # 0 SpineBase
            (320, 220, 0.95),  # 1 SpineMid
            (320, 137, 0.95),  # 2 Neck
            (320, 110, 0.95),  # 3 Head
            (275, 170, 0.95),  # 4 ShoulderLeft
            (240, 225, 0.95),  # 5 ElbowLeft
            (225, 275, 0.92),  # 6 WristLeft
            (218, 295, 0.90),  # 7 HandLeft
            (365, 170, 0.95),  # 8 ShoulderRight
            (405, 220, 0.95),  # 9 ElbowRight
            (425, 270, 0.95),  # 10 WristRight
            (435, 290, 0.94),  # 11 HandRight
            (298, 275, 0.95),  # 12 HipLeft
            (295, 355, 0.95),  # 13 KneeLeft
            (292, 430, 0.95),  # 14 AnkleLeft
            (288, 448, 0.90),  # 15 FootLeft
            (342, 275, 0.95),  # 16 HipRight
            (345, 355, 0.95),  # 17 KneeRight
            (348, 430, 0.95),  # 18 AnkleRight
            (352, 448, 0.90),  # 19 FootRight
            (320, 165, 0.95),  # 20 SpineShoulder
            (212, 312, 0.90),  # 21 HandTipLeft
            (236, 286, 0.88),  # 22 ThumbLeft
            (445, 310, 0.92),  # 23 HandTipRight
            (416, 282, 0.90),  # 24 ThumbRight
        ]
        green, orange, white = COLOR_BONE_TRACKED, COLOR_BONE_INFERRED, COLOR_JOINT_TRACKED
        # Published confidences: left forearm guessed, right foot lost
        conf = [0.95] * 25
        conf[6], conf[19] = INFERRED_MIN_CONF, INFERRED_MIN_CONF - 0.01
        out = ov.draw_skeleton(canvas.copy(), px, joint_conf=conf)

        def at(joint):
            return tuple(int(v) for v in out[px[joint][1], px[joint][0]])

        def bone(a, b):
            """The color family of the strongest pixel around the middle of the bone (its edges are anti-aliased)."""
            x, y = (px[a][0] + px[b][0]) // 2, (px[a][1] + px[b][1]) // 2
            c = max(out[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3).tolist(), key=sum)
            return None if sum(c) == 0 else (green if c[1] > c[2] else orange)

        for j in (0, 2, 3, 5, 7, 21, 24):
            self.assertEqual(at(j), white, j)
        self.assertEqual(at(6), orange)
        self.assertEqual(at(19), (0, 0, 0))
        self.assertEqual([bone(0, 1), bone(16, 17), bone(5, 6), bone(18, 19)], [green, green, orange, None])
        # Without published confidences the pixel ones decide
        px[13] = (*px[13][:2], TRACKED_MIN_CONF - 0.01)
        out = ov.draw_skeleton(canvas.copy(), px, player_idx=1, show_badge=True)
        self.assertEqual(at(13), orange)

    def test_thresholds_match_the_dll(self):
        """The colors must say what the game gets: same limits as confToTrackingState."""
        import re
        from pathlib import Path

        src = (Path(__file__).resolve().parent.parent / "tools/legacy20_src/legacy20.cpp").read_text(encoding="utf-8")
        body = src[src.index("TrackingState confToTrackingState") :][:300]
        self.assertEqual([float(v) for v in re.findall(r"conf >= ([0-9.]+)f", body)], [TRACKED_MIN_CONF, INFERRED_MIN_CONF])

    def test_room_is_dark_grey_and_the_player_light(self):
        ov = TrackingOverlay()
        frame = np.full((240, 320, 3), (200, 90, 30), dtype=np.uint8)
        ov.draw_depth_room(frame, (40, 0, 240, 240))
        self.assertEqual(tuple(frame[10, 10]), (200, 90, 30))   # outside the video
        room = frame[10, 60]
        self.assertTrue(room[0] == room[1] == room[2] and room[0] < 90)
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[60:200, 80:140] = 1
        one = ov.draw_multi_player_silhouettes(frame.copy(), mask)
        self.assertGreater(int(one[120, 110, 0]), int(room[0]) + 60)
        self.assertEqual(int(np.ptp(one[60:200, 78:142].astype(int), axis=2).max()), 0)   # alone: no player color
        mask[60:200, 180:240] = 2
        two = ov.draw_multi_player_silhouettes(frame.copy(), mask)
        colors = {tuple(int(v) for v in c) for c in two.reshape(-1, 3)}
        self.assertTrue({COLOR_P1_SILHOUETTE, COLOR_P2_SILHOUETTE} <= colors)


class TestCreditsAndInfoDialog(unittest.TestCase):
    def test_credits_dialog_runtime_info_and_offscreen_instantiation(self):
        import os
        from assets import ICON_INFO_PATH
        from sensor import ENGINE_NAME, ENGINE_VERSION
        from ui.credits_dialog import CreditsInfoDialog, collect_runtime_info

        self.assertTrue(ICON_INFO_PATH.is_file(), f"Missing info icon at {ICON_INFO_PATH}")
        self.assertEqual(ENGINE_NAME, "Skalitz Tracking Engine")
        self.assertRegex(ENGINE_VERSION, r"^\d+\.\d+\.\d+$")

        info = collect_runtime_info()
        self.assertEqual(info["engine_version"], f"v{ENGINE_VERSION}")
        self.assertNotEqual(info["mediapipe"], "N/A")

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        import ui

        _app = QApplication.instance() or QApplication([])
        dlg = CreditsInfoDialog()
        self.assertIn("Credits & Information", dlg.windowTitle())
        dlg.close()

        win = ui.LegacySensorQtGUI(auto_discover=False)
        self.assertTrue(hasattr(win, "btn_settings"))
        self.assertFalse(hasattr(win, "btn_credits_info"))
        self.assertFalse(hasattr(win, "btn_experimental"))
        self.assertTrue(hasattr(win, "root_stack"))
        from skalitz.kinematics.play_space_calibrator import play_space_calibration_enabled
        self.assertEqual(win.root_stack.count(), 3 if play_space_calibration_enabled() else 2)
        self.assertTrue(hasattr(win, "settings_page"))
        self.assertEqual(win.settings_page.btn_back.text(), "<")
        self.assertEqual(win.settings_page.tab_stack.count(), 3)
        self.assertFalse(hasattr(win.settings_page, "btn_tab_shenanigans"))
        self.assertFalse(hasattr(win, "weather_balloon"))
        self.assertTrue(hasattr(win, "experimental_page"))
        self.assertTrue(hasattr(win, "credits_page"))
        self.assertTrue(win.credits_page.btn_check_updates.isHidden())
        self.assertFalse(win.settings_page.btn_check_updates.isHidden())
        self.assertNotIn(win.chk_hud, win.display_card.findChildren(type(win.chk_hud)))
        self.assertFalse(hasattr(win, "btn_tab_exp"))
        win.controller.cleanup()
        win.close()

    def test_v0132_experimental_relocation_auto_frame_removal_and_dark_mode(self):
        """v0.13.2: Verifies Auto-Framing removal, Experimental sidebar full-window page, and live Dark Mode."""
        import os
        import sensor
        from sensor.config_manager import DEFAULT_CONFIG

        # 1) Auto-Framing completely removed
        self.assertFalse(hasattr(sensor, "FaceFollowPTZ"))
        for k in (
            "face_follow_enabled",
            "face_follow_zoom",
            "face_follow_smoothing",
            "face_follow_y_bias",
            "face_follow_spin_fallback",
            "face_follow_adaptive_zoom",
        ):
            self.assertNotIn(k, DEFAULT_CONFIG)
        self.assertIn("dark_mode", DEFAULT_CONFIG)
        self.assertIs(DEFAULT_CONFIG["dark_mode"], False)

        # 2) Stylesheet & Palette tokens swap cleanly
        from ui.theme import PALETTE, PALETTE_LIGHT, PALETTE_DARK, apply_theme_palette, is_dark_mode
        from ui.styles import build_main_stylesheet

        dark_qss = build_main_stylesheet("Inter Tight", "National Park", "arrow.png", dark_mode=True)
        light_qss = build_main_stylesheet("Inter Tight", "National Park", "arrow.png", dark_mode=False)
        self.assertIn(PALETTE_DARK["bg_window"], dark_qss)
        self.assertIn(PALETTE_LIGHT["bg_window"], light_qss)
        self.assertNotEqual(PALETTE_DARK["bg_window"], PALETTE_LIGHT["bg_window"])

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        import ui

        app = QApplication.instance() or QApplication([])
        win = ui.LegacySensorQtGUI(auto_discover=False)
        orig_dark = bool(win.cfg.get("dark_mode", False))

        # 3) Unified Settings full-window view (root_stack index 1) with 3 tabs (General, Experimental, About)
        self.assertFalse(hasattr(win, "btn_tab_exp"))
        self.assertFalse(hasattr(win, "chk_face"))
        self.assertFalse(hasattr(win, "btn_experimental"))
        self.assertTrue(hasattr(win, "btn_settings"))
        self.assertEqual(win.root_stack.indexOf(win.settings_page), 1)
        self.assertEqual(win.stacked_view.count(), 5)

        win._open_settings_page("general")
        app.processEvents()
        self.assertEqual(win.settings_page.active_tab, "general")
        # Toggle Display Stats Overlay from Settings -> General
        prev_hud = bool(win.cfg.get("show_hud", True))
        win.settings_page.chk_hud.setChecked(not prev_hud)
        app.processEvents()
        self.assertEqual(win.cfg["show_hud"], not prev_hud)
        win.settings_page.chk_hud.setChecked(prev_hud)
        app.processEvents()

        win._open_experimental_page()
        app.processEvents()
        self.assertEqual(win.settings_page.active_tab, "experimental")
        win._open_credits_dialog()
        app.processEvents()
        self.assertEqual(win.settings_page.active_tab, "about")
        win._close_settings_page()
        app.processEvents()

        # 4) Live Dark Mode toggle round-trip without crashing any page
        win._apply_theme(True)
        self.assertTrue(is_dark_mode())
        self.assertEqual(PALETTE["bg_window"], PALETTE_DARK["bg_window"])
        self.assertTrue(win.experimental_page.chk_dark_mode.isChecked())
        self.assertIn(PALETTE_DARK["bg_card"], win.styleSheet())

        win._apply_theme(False)
        self.assertFalse(is_dark_mode())
        self.assertEqual(PALETTE["bg_window"], PALETTE_LIGHT["bg_window"])
        self.assertFalse(win.experimental_page.chk_dark_mode.isChecked())
        self.assertIn(PALETTE_LIGHT["bg_card"], win.styleSheet())

        # Restore initial theme state cleanly
        apply_theme_palette(orig_dark)
        win.controller.cleanup()
        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
