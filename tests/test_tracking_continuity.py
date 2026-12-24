"""
Regression tests for 1P tracking continuity: longer inertial bridging for in-frame dropouts,
no peripheral darkening once the dancer is lost, and per-frame missing-joint telemetry.
All inputs are synthetic: no camera, game or MediaPipe model is used.
"""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skalitz.engine.async_pipeline import _missing_joint_names
from skalitz.engine.tracker import SkalitzTracker
from skalitz.kinematics.landmarks import KINECT25_JOINT_NAMES
from skalitz.types import RawPoseDetection
from skalitz.vision.person_lock import InertialCoastingFilter
from tests.test_level1_optimizations import _make_standing_pose

DT = 1.0 / 60.0


def _bridged_ms(spine_x: float, cfg=None, **coast_kwargs) -> float:
    """Feeds 2 real frames with the Spine at `spine_x` (pixels, 640-wide) then coasts until it gives up."""
    filt = InertialCoastingFilter(cfg=cfg or {})
    joints_3d = [(0.0, 0.0, 2.0, 0.95)] * 25
    joints_2d = [(int(spine_x), 240, 0.95)] * 25
    filt.record_valid_frame(joints_3d, joints_2d, None, dt=DT)
    filt.record_valid_frame(joints_3d, joints_2d, None, dt=DT)
    frames = 0
    while frames < 200:
        ok, *_ = filt.coast(dt=DT, frame_w=640, frame_h=480, **coast_kwargs)
        if not ok:
            break
        frames += 1
    return frames * DT * 1000.0


class TestInFrameCoasting(unittest.TestCase):
    def test_dropout_mid_frame_is_bridged_650ms(self):
        self.assertGreaterEqual(_bridged_ms(320), 600.0)
        self.assertLessEqual(_bridged_ms(320), 670.0)

    def test_dropout_at_frame_edge_keeps_short_budget(self):
        # A dancer leaving through the side keeps the original 250 ms budget
        self.assertLessEqual(_bridged_ms(20), 260.0)
        self.assertLessEqual(_bridged_ms(620), 260.0)

    def test_explicit_overrides_are_untouched(self):
        # 2P / crowded callers pass their own budget; the in-frame rule must not stretch it
        self.assertLessEqual(_bridged_ms(320, max_ms_override=450.0), 460.0)

    def test_inframe_budget_is_configurable(self):
        self.assertLessEqual(_bridged_ms(320, cfg={"inertial_coasting_inframe_max_ms": 300.0}), 310.0)


class _ScriptedBackend:
    """Returns the standing pose for `pose_frames` calls, then nothing; keeps a copy of every input."""

    def __init__(self, pose_frames: int):
        self.world, self.norm = _make_standing_pose(0.50)
        self.pose_frames = pose_frames
        self.inputs = []

    def detect_video(self, img_rgb, ts_ms):
        self.inputs.append(np.array(img_rgb, copy=True))
        if len(self.inputs) <= self.pose_frames:
            return [RawPoseDetection(world_landmarks=self.world, norm_landmarks=self.norm, segmentation_mask=None)]
        return []

    def close(self):
        pass


class TestLostDancerSeesWholeFrame(unittest.TestCase):
    def test_edges_are_full_brightness_after_tracking_drops(self):
        backend = _ScriptedBackend(pose_frames=20)
        tracker = SkalitzTracker(
            backend=backend, max_players=1, cfg={"entry_confirm_frames": 1, "stereo_mode": "disabled"}
        )
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        tracked = []
        try:
            for i in range(90):
                res = tracker.process_frame_multi(frame, capture_ts=100.0 + i * DT)
                p = res.players[0] if res.players else None
                tracked.append(bool(p is not None and p.tracked))
        finally:
            tracker.close()

        def edge_ratio(img):
            return float(img[:, :8].mean()) / max(1.0, float(img[:, 300:340].mean()))

        # While the dancer is live and locked, the far edges are attenuated (the feature still works)
        self.assertTrue(all(tracked[8:20]))
        self.assertLess(edge_ratio(backend.inputs[18]), 0.5)
        # The pose vanished at call 21 from mid-frame: coasting bridges ~650 ms (~39 frames at 60 FPS)
        self.assertTrue(all(tracked[20:55]))
        self.assertFalse(any(tracked[62:]))
        # Once lost, MediaPipe must get the whole picture at full brightness to find the dancer again
        for img in backend.inputs[64:]:
            self.assertGreater(edge_ratio(img), 0.95)


class TestMissingJointTelemetry(unittest.TestCase):
    def test_names_follow_the_count_threshold(self):
        joints = [(0.0, 0.0, 2.0, 0.9)] * 25
        joints[7] = (0.0, 0.0, 2.0, 0.2)   # HandLeft
        joints[19] = (0.0, 0.0, 2.0, 0.3)  # FootRight sits exactly on the threshold -> missing
        self.assertEqual(_missing_joint_names(joints), "HandLeft|FootRight")
        self.assertEqual(_missing_joint_names([(0.0, 0.0, 2.0, 0.9)] * 25), "")
        self.assertEqual(_missing_joint_names(None), "")
        self.assertEqual(len(KINECT25_JOINT_NAMES), 25)
        self.assertEqual(KINECT25_JOINT_NAMES[2], "Neck")
        self.assertEqual(KINECT25_JOINT_NAMES[20], "SpineShoulder")

    def test_csv_carries_coasting_and_missing_joints(self):
        from sensor.session_logger import SessionLogger

        with tempfile.TemporaryDirectory(prefix="legacy_cont_telem_") as td:
            logger = SessionLogger(logs_dir=td)
            logger.initialize(wipe_old_logs=True, backup_previous=False)
            logger.start_telemetry_tracking(source="camera")
            logger.record_telemetry_sample(ts_ms=1000, joints_tracked_count=18, coasting=True,
                                           missing_joints="HandLeft|FootRight")
            logger.record_telemetry_sample(ts_ms=1017)
            logger.stop_telemetry_tracking({})
            logger.close()
            with open(Path(td, "session_telemetry.csv"), "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual((rows[0]["coasting"], rows[0]["missing_joints"]), ("1", "HandLeft|FootRight"))
        self.assertEqual((rows[1]["coasting"], rows[1]["missing_joints"]), ("0", ""))


if __name__ == "__main__":
    unittest.main()
