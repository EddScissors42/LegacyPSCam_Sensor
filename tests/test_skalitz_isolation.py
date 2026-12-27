"""
Architectural Isolation Tests for the Skalitz Tracking Engine (`skalitz/`)
and the isolated MediaPipe Backend (`pose_backends/mediapipe/`).

Enforces via AST static analysis that `skalitz/` NEVER imports:
  - `mediapipe`
  - `PySide6` or `ui`
  - `sensor`
  - `pose_backends` (callers inject `backend=` or `backend_factory=`)
  - `ctypes.windll` (Win32)
and verifies `SkalitzTracker` runs end-to-end with a pure-Python mock `PoseBackend`.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class TestSkalitzIsolation(unittest.TestCase):
    def test_ast_skalitz_has_zero_mediapipe_ui_sensor_or_win32_imports(self):
        skalitz_dir = BASE_DIR / "skalitz"
        self.assertTrue(skalitz_dir.is_dir(), "skalitz/ package directory must exist")

        forbidden_roots = {"mediapipe", "PySide6", "ui", "sensor", "pose_backends"}
        py_files = sorted(skalitz_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15, "Expected all Skalitz Engine modules under skalitz/")

        for py_path in py_files:
            rel = py_path.relative_to(BASE_DIR)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            forbidden_roots,
                            f"{rel}:{node.lineno} must not import forbidden module '{alias.name}'",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(
                            top,
                            forbidden_roots,
                            f"{rel}:{node.lineno} must not import from forbidden module '{node.module}'",
                        )
                elif isinstance(node, ast.Attribute):
                    if node.attr == "windll":
                        self.fail(f"{rel}:{node.lineno} must not access ctypes.windll inside skalitz/")
                elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                    fn = node.func
                    name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
                    if name in ("import_module", "__import__") and isinstance(node.args[0].value, str):
                        self.assertNotIn(
                            node.args[0].value.split(".")[0],
                            forbidden_roots,
                            f"{rel}:{node.lineno} must not import '{node.args[0].value}' dynamically",
                        )

    def test_tracker_without_backend_or_factory_raises(self):
        """skalitz/ never falls back to a concrete backend: the caller has to inject one."""
        from skalitz.engine.tracker import SkalitzTracker

        with self.assertRaisesRegex(TypeError, "backend_factory"):
            SkalitzTracker(max_players=1, cfg={"stereo_mode": "disabled"})
        from skalitz import types as t

        self.assertTrue(hasattr(t, "PoseBackendFactory"), "skalitz/types.py declares the factory Protocol")

    def test_mediapipe_only_imported_inside_pose_backends_mediapipe(self):
        """Ensures `mediapipe` is strictly confined to `pose_backends/mediapipe/`."""
        for folder in ("skalitz", "sensor", "ui"):
            base = BASE_DIR / folder
            if not base.is_dir():
                continue
            for py_path in base.rglob("*.py"):
                rel = py_path.relative_to(BASE_DIR)
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(rel))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(
                                alias.name.split(".")[0],
                                "mediapipe",
                                f"{rel} must not import mediapipe directly (confine to pose_backends/mediapipe/)",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotEqual(
                            node.module.split(".")[0],
                            "mediapipe",
                            f"{rel} must not import from mediapipe directly (confine to pose_backends/mediapipe/)",
                        )

    def test_skalitz_tracker_runs_end_to_end_with_mock_backend(self):
        from skalitz.engine.tracker import SkalitzTracker
        from skalitz.types import PoseBackend, RawPoseDetection

        class _MockPoseBackend:
            name = "mock"
            model_variant = "full"

            def __init__(self) -> None:
                self.calls = 0
                self.closed = False

            def detect_video(self, image_rgb: np.ndarray, timestamp_ms: int) -> List[RawPoseDetection]:
                self.calls += 1
                lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
                lm[0] = SimpleNamespace(x=0.50, y=0.20, z=0.0, visibility=0.95, presence=0.95)
                lm[11] = SimpleNamespace(x=0.40, y=0.35, z=0.0, visibility=0.95, presence=0.95)
                lm[12] = SimpleNamespace(x=0.60, y=0.35, z=0.0, visibility=0.95, presence=0.95)
                lm[23] = SimpleNamespace(x=0.43, y=0.62, z=0.0, visibility=0.95, presence=0.95)
                lm[24] = SimpleNamespace(x=0.57, y=0.62, z=0.0, visibility=0.95, presence=0.95)
                lm[27] = SimpleNamespace(x=0.44, y=0.88, z=0.0, visibility=0.95, presence=0.95)
                lm[28] = SimpleNamespace(x=0.56, y=0.88, z=0.0, visibility=0.95, presence=0.95)
                return [RawPoseDetection(world_landmarks=lm, norm_landmarks=lm, segmentation_mask=None)]

            def reconfigure(self, **kwargs) -> None:
                pass

            def close(self) -> None:
                self.closed = True

        mock_backend = _MockPoseBackend()
        self.assertIsInstance(mock_backend, PoseBackend)

        tracker = SkalitzTracker(
            max_players=1,
            cfg={"entry_confirm_frames": 1, "single_person_lock": False, "segmentation_mode": "fast"},
            backend=mock_backend,
        )
        try:
            frame = np.full((480, 640, 3), 120, dtype=np.uint8)
            multi = tracker.process_frame_multi(frame)
            self.assertEqual(mock_backend.calls, 1)
            self.assertTrue(multi.any_tracked)
            self.assertIsNotNone(multi.primary_player)
            self.assertEqual(len(multi.primary_player.kinect_joints), 25)
        finally:
            tracker.close()
            self.assertTrue(mock_backend.closed)

    def test_skalitz_tracker_modular_mixins_and_reexports(self):
        from skalitz.engine.crop_scheduler import PendingRelayJob, TrackerCropSchedulerMixin
        from skalitz.engine.game_slots import TrackerGameSlotsMixin, _partial_pose_inside
        from skalitz.engine.second_player_probe import TrackerProbeAndIdleMixin
        from skalitz.engine.tracker import (
            PendingRelayJob as ReexportedJob,
            SkalitzTracker,
            _partial_pose_inside as reexported_partial,
        )

        self.assertTrue(issubclass(SkalitzTracker, TrackerCropSchedulerMixin))
        self.assertTrue(issubclass(SkalitzTracker, TrackerGameSlotsMixin))
        self.assertTrue(issubclass(SkalitzTracker, TrackerProbeAndIdleMixin))
        self.assertIs(ReexportedJob, PendingRelayJob)
        self.assertIs(reexported_partial, _partial_pose_inside)
        for attr in (
            "_compute_parallel_2p_crops",
            "_rescue_lost_partner",
            "_admit_for_game",
            "_release_duplicate_slots",
            "_to_game_slots",
            "_maybe_probe_second_player",
            "_idle_skip_search",
        ):
            self.assertTrue(hasattr(SkalitzTracker, attr), f"Missing delegated method {attr}")


if __name__ == "__main__":
    unittest.main()
