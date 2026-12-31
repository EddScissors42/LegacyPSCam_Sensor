"""
Characterization tests for the contract between the Skalitz engine (`skalitz/engine/`) and its
pose backend (`pose_backends/`):
  - the exact set of backend members the engine reaches (declared or duck-typed);
  - the factory call `SkalitzTracker` makes when no backend is injected (and the TypeError when
    neither `backend=` nor `backend_factory=` is given: skalitz/ has no default backend);
  - reconfigure/close and the rebuild-after-close quirk;
  - the `detector` handle, crop-lane ensure semantics, the BGR-crop literal-True check and the
    relay ring size.
All inputs are synthetic: no camera and no model file are used.
"""
from __future__ import annotations

import ast
import sys
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from skalitz.engine.tracker import LEFT_SHOULDER, RIGHT_SHOULDER, SkalitzTracker  # noqa: E402

# Every backend member skalitz/engine touches. Changed on purpose only.
PINNED_BACKEND_SURFACE = {
    "detect_video",
    "crop_gamma_lut",
    "reconfigure",
    "close",
    "detect_video_crops",
    "crops_ready",
    "supports_bgr_crops",
    "submit_video_crops",
    "ensure_crop_lanes",   # public name, looked up first
    "_ensure_crop_lanes",  # pre-public name, fallback
    "relay_worker_count",
    "submit_video_relay",
    "submit_second_player_probe",
    "set_low_fps_tracking",
    "low_fps_tracking",
    "model_path",
    "detector",
}

# skalitz.types probe helpers and the backend members each one reads.
HELPER_MEMBERS = {
    "backend_detector_handle": {"detector"},
    "backend_takes_bgr_crops": {"supports_bgr_crops"},
    "backend_has_crops": {"detect_video_crops"},
    "backend_relay_lanes": {"relay_worker_count"},
    "backend_crops_ready": {"crops_ready"},
    "backend_crop_lane_ensurer": {"ensure_crop_lanes", "_ensure_crop_lanes"},
}

ENGINE_FILES = ("tracker.py", "crop_scheduler.py", "second_player_probe.py", "game_slots.py")


def _is_backend_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "backend":
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "backend"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def _scan_backend_surface() -> set:
    found = set()
    for fname in ENGINE_FILES:
        path = BASE_DIR / "skalitz" / "engine" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                if not _is_backend_expr(node.args[0]):
                    continue
                if node.func.id in ("getattr", "hasattr") and len(node.args) >= 2:
                    arg = node.args[1]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        found.add(arg.value)
                elif node.func.id in HELPER_MEMBERS:
                    found |= HELPER_MEMBERS[node.func.id]
            elif isinstance(node, ast.Attribute) and _is_backend_expr(node.value):
                found.add(node.attr)
    return found


def _dancer(cx: float, vis: float = 0.95, h: float = 0.75):
    lms = [SimpleNamespace(x=cx, y=0.15 + h * i / 32.0, z=0.0, visibility=vis, presence=vis) for i in range(33)]
    lms[LEFT_SHOULDER] = SimpleNamespace(x=cx + 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    lms[RIGHT_SHOULDER] = SimpleNamespace(x=cx - 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    return SimpleNamespace(norm_landmarks=lms, world_landmarks=lms, segmentation_mask=None)


def _make_norm_lm(cx: float = 0.50, cy: float = 0.50, bw: float = 0.14, bh: float = 0.42):
    lms = []
    for i in range(33):
        x, y = cx, cy
        if i == 0:
            y = cy - bh * 0.45
        elif i == 11:
            x, y = cx - bw * 0.5, cy - bh * 0.25
        elif i == 12:
            x, y = cx + bw * 0.5, cy - bh * 0.25
        elif i == 15:
            x, y = cx - bw * 0.7, cy
        elif i == 16:
            x, y = cx + bw * 0.7, cy
        elif i == 23:
            x, y = cx - bw * 0.35, cy + bh * 0.08
        elif i == 24:
            x, y = cx + bw * 0.35, cy + bh * 0.08
        elif i in (27, 29, 31):
            x, y = cx - bw * 0.3, cy + bh * 0.48
        elif i in (28, 30, 32):
            x, y = cx + bw * 0.3, cy + bh * 0.48
        lms.append(SimpleNamespace(x=float(x), y=float(y), z=0.0, visibility=0.95, presence=0.95))
    return lms


def _make_world_lm():
    return [
        SimpleNamespace(x=(-0.18 if i % 2 == 1 else 0.18), y=-0.5 + (i / 33.0), z=0.0, visibility=0.95, presence=0.95)
        for i in range(33)
    ]


class _CoreBackend:
    """Mock-free backend with only the core PoseBackend members; records reconfigure/close."""

    name = "fake_core"
    model_variant = "full"

    def __init__(self) -> None:
        self.reconfigure_calls = []
        self.close_calls = 0

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def reconfigure(self, **kwargs) -> None:
        self.reconfigure_calls.append(kwargs)

    def close(self) -> None:
        self.close_calls += 1


def _factory_spy(record: list, product=None):
    def spy(*args, **kwargs):
        record.append((args, kwargs))
        return product if product is not None else _spy_backend()
    return spy


def _spy_backend(detector=None):
    return SimpleNamespace(
        model_path=Path("x.task"),
        detector=detector if detector is not None else object(),
        reconfigure=mock.Mock(),
        close=mock.Mock(),
        detect_video=lambda *a: [],
    )


class _LaneBackend:
    """2P crop-lane fake: BGR crops, pipelined submit; ensure name and result set per test."""

    name = "fake_lanes"
    model_variant = "full"
    supports_bgr_crops = True

    def __init__(self, relay_worker_count=2) -> None:
        self.relay_worker_count = relay_worker_count
        self.submit_calls = []

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def detect_video_crops(self, image, timestamp_ms, crop_boxes, **_kw):
        return [(None, b) for b in crop_boxes]

    def submit_video_crops(self, image_bgr, timestamp_ms, crop_boxes, lane, *, max_crop_w=256):
        self.submit_calls.append(lane)
        fut: Future = Future()
        fut.set_result(([(None, b) for b in crop_boxes], 1.0))
        return fut

    def reconfigure(self, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


class _RelayRingBackend:
    name = "fake_relay"
    model_variant = "full"

    def __init__(self, relay_worker_count) -> None:
        self.relay_worker_count = relay_worker_count

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def submit_video_relay(self, image_rgb, timestamp_ms):
        fut: Future = Future()
        fut.set_result(([], 5.0))
        return fut

    def reconfigure(self, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


class TestBackendSurface(unittest.TestCase):
    def test_skalitz_backend_surface_is_pinned(self):
        self.assertEqual(_scan_backend_surface(), PINNED_BACKEND_SURFACE)

    def test_mediapipe_backend_class_implements_every_capability(self):
        try:
            from pose_backends.mediapipe.backend import MediaPipePoseBackend
        except ImportError as exc:  # pragma: no cover - mediapipe missing
            self.skipTest(f"mediapipe not available: {exc}")
        # Data members are instance attributes assigned in __init__ (no model is loaded here)
        instance_attrs = {"model_path", "model_variant", "low_fps_tracking", "detector", "supports_bgr_crops", "relay_worker_count"}
        extra = {"set_relay_worker_count", "set_relay_thread_init", "wait_warm", "duo_lane_offset"}
        for member in sorted((PINNED_BACKEND_SURFACE - instance_attrs) | extra):
            self.assertTrue(hasattr(MediaPipePoseBackend, member), member)
        src = Path(sys.modules[MediaPipePoseBackend.__module__].__file__)
        tree = ast.parse(src.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MediaPipePoseBackend")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        assigned = {
            t.attr
            for node in ast.walk(init)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
        }
        for member in sorted(instance_attrs):
            self.assertIn(member, assigned, member)
        self.assertIsInstance(MediaPipePoseBackend.name, str)

    def test_public_and_private_crop_lane_names_are_the_same_function(self):
        try:
            from pose_backends.mediapipe.backend import MediaPipePoseBackend
        except ImportError as exc:  # pragma: no cover - mediapipe missing
            self.skipTest(f"mediapipe not available: {exc}")
        self.assertIs(MediaPipePoseBackend.ensure_crop_lanes, MediaPipePoseBackend._ensure_crop_lanes)


class TestProbeHelpers(unittest.TestCase):
    """skalitz.types probe helpers match the inline expressions they replace, for every kind of double."""

    def _doubles(self):
        return [
            None,
            SimpleNamespace(),
            mock.MagicMock(),
            SimpleNamespace(detector="d", supports_bgr_crops=True, detect_video_crops=lambda *a, **k: [],
                            relay_worker_count=3, crops_ready=lambda: False),
            SimpleNamespace(supports_bgr_crops=1, relay_worker_count=0, crops_ready=lambda: 0),
            SimpleNamespace(relay_worker_count=None),
            SimpleNamespace(relay_worker_count=7),
            SimpleNamespace(relay_worker_count="3"),
        ]

    def test_helpers_match_the_old_inline_expressions(self):
        from skalitz import types as t

        for be in self._doubles():
            with self.subTest(backend=type(be).__name__):
                self.assertIs(t.backend_detector_handle(be), getattr(be, "detector", be))
                self.assertIs(t.backend_takes_bgr_crops(be), getattr(be, "supports_bgr_crops", False) is True)
                self.assertIs(t.backend_has_crops(be), hasattr(be, "detect_video_crops"))
                self.assertEqual(
                    t.backend_relay_lanes(be), max(2, min(4, int(getattr(be, "relay_worker_count", 2) or 2)))
                )
                ready = getattr(be, "crops_ready", None)
                self.assertIs(t.backend_crops_ready(be), True if ready is None else bool(ready()))

    def test_crop_lane_ensurer_prefers_the_public_name(self):
        from skalitz.types import backend_crop_lane_ensurer

        def pub(n):
            return True

        def priv(n):
            return False

        self.assertIsNone(backend_crop_lane_ensurer(None))
        self.assertIsNone(backend_crop_lane_ensurer(SimpleNamespace()))
        self.assertIs(backend_crop_lane_ensurer(SimpleNamespace(_ensure_crop_lanes=priv)), priv)
        self.assertIs(backend_crop_lane_ensurer(SimpleNamespace(ensure_crop_lanes=pub)), pub)
        self.assertIs(backend_crop_lane_ensurer(SimpleNamespace(ensure_crop_lanes=pub, _ensure_crop_lanes=priv)), pub)
        self.assertIsNotNone(backend_crop_lane_ensurer(mock.MagicMock()))

    def test_capability_protocols_are_exported_and_core_protocol_unchanged(self):
        import skalitz
        from skalitz import types as t

        for name in ("PoseBackendFactory", "CropPoseBackend", "PipelinedCropBackend", "RelayPoseBackend",
                     "SecondPlayerProbeBackend", "LowFpsTrackingBackend"):
            self.assertIs(getattr(skalitz, name), getattr(t, name))
            self.assertIn(name, t.__all__)
        fn = lambda *a, **k: None  # noqa: E731
        core = SimpleNamespace(name="n", model_variant="full", detect_video=fn, reconfigure=fn, close=fn)
        self.assertIsInstance(core, t.PoseBackend, "the core Protocol still needs only its 5 members")


class TestDefaultFactoryCall(unittest.TestCase):
    CFG = {"low_end_mode": True, "segmentation_mode": "fast", "stereo_mode": "disabled"}

    def _assert_pinned_call(self, tracker, record, detector):
        from skalitz.engine.gpu_accelerator import get_gpu_accelerator

        self.assertEqual(len(record), 1)
        args, kwargs = record[0]
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], tracker.cfg)
        kwargs = dict(kwargs)
        self.assertIs(kwargs.pop("gpu_accelerator"), get_gpu_accelerator())
        self.assertEqual(
            kwargs,
            {
                "model_path": None,
                "model_variant": "full",
                "max_players": 2,
                "detection_confidence": 0.6,
                "use_segmentation": True,
                "infer_quality_mode": tracker.infer_quality_mode,
                "segmentation_mode": tracker.segmentation_mode,
                "use_lite_model": True,
            },
        )
        self.assertEqual(tracker.model_path, Path("x.task"))
        self.assertIs(tracker.detector, detector)
        tracker.backend.reconfigure.assert_not_called()

    def test_no_backend_and_no_factory_raises(self):
        """No default backend: the legacy pose_backends fallback is gone and is never consulted."""
        with mock.patch("pose_backends.create_pose_backend", side_effect=AssertionError("default factory used")):
            with self.assertRaisesRegex(TypeError, r"backend= or backend_factory="):
                SkalitzTracker(cfg=dict(self.CFG), max_players=2, detection_confidence=0.6)

    def test_injected_factory_receives_identical_call(self):
        record: list = []
        sentinel = object()
        with mock.patch("pose_backends.create_pose_backend", side_effect=AssertionError("default factory used")):
            tracker = SkalitzTracker(
                cfg=dict(self.CFG), max_players=2, detection_confidence=0.6,
                backend_factory=_factory_spy(record, _spy_backend(sentinel)),
            )
        try:
            self._assert_pinned_call(tracker, record, sentinel)
        finally:
            tracker.close()

    def test_injected_backend_wins_over_the_factory(self):
        record: list = []
        be = _CoreBackend()
        tracker = SkalitzTracker(
            max_players=1, cfg={"stereo_mode": "disabled"}, backend=be, backend_factory=_factory_spy(record)
        )
        try:
            self.assertIs(tracker.backend, be)
            self.assertEqual(record, [])
        finally:
            tracker.close()

    def test_positional_order_is_unchanged(self):
        import inspect

        params = list(inspect.signature(SkalitzTracker.__init__).parameters)
        self.assertEqual(
            params,
            ["self", "model_path", "detection_confidence", "smoothing_alpha", "target_height_m", "cfg",
             "model_variant", "max_players", "backend", "backend_factory"],
        )


class TestInjectedBackendLifecycle(unittest.TestCase):
    def test_injected_backend_reconfigure_and_close_contract(self):
        from skalitz.engine.gpu_accelerator import wants_mediapipe_gpu_delegate

        be = _CoreBackend()
        tracker = SkalitzTracker(max_players=1, cfg={"stereo_mode": "disabled"}, backend=be)
        try:
            self.assertEqual(be.reconfigure_calls, [], "an injected backend is not reconfigured at init")
            tracker.update_settings(detection_confidence=tracker.detection_confidence + 0.1)
            eff_seg = tracker._effective_segmentation_mode()
            self.assertEqual(
                be.reconfigure_calls,
                [
                    {
                        "max_players": tracker.max_players,
                        "detection_confidence": tracker.detection_confidence,
                        "use_segmentation": eff_seg != "geometric",
                        "infer_quality_mode": tracker.infer_quality_mode,
                        "segmentation_mode": eff_seg,
                        "gpu_acceleration_enabled": wants_mediapipe_gpu_delegate(tracker.cfg),
                    }
                ],
            )
            self.assertIs(tracker.detector, be)
            tracker.close()
            self.assertEqual(be.close_calls, 1)
            self.assertIsNone(tracker.backend)
            self.assertIsNone(tracker.detector)

            # Rebuild-after-close quirk: a later reinit needs a factory, and none was injected
            with mock.patch("pose_backends.create_pose_backend", side_effect=AssertionError("default factory used")):
                with self.assertRaisesRegex(TypeError, "backend_factory"):
                    tracker.update_settings(detection_confidence=tracker.detection_confidence + 0.2)
            self.assertIsNone(tracker.backend)
            self.assertIsNone(tracker.detector)
            self.assertEqual(be.reconfigure_calls[1:], [], "the closed backend is not touched again")
        finally:
            tracker.close()

    def test_rebuild_after_close_goes_through_the_stored_factory(self):
        record: list = []
        be = _CoreBackend()
        rebuilt = _spy_backend()
        tracker = SkalitzTracker(
            max_players=1, cfg={"stereo_mode": "disabled"}, backend=be, backend_factory=_factory_spy(record, rebuilt)
        )
        try:
            tracker.close()
            with mock.patch("pose_backends.create_pose_backend", side_effect=AssertionError("default factory used")):
                tracker.update_settings(detection_confidence=tracker.detection_confidence + 0.2)
            self.assertEqual(len(record), 1)
            self.assertIs(record[0][0][0], tracker.cfg)
            self.assertIs(tracker.backend, rebuilt)
            self.assertIs(tracker.detector, rebuilt.detector)
        finally:
            tracker.close()

    def test_trackers_built_without_init_have_no_factory(self):
        """Trackers built with __new__ (no __init__) have no stored factory and no default to fall back to."""
        tracker = SkalitzTracker.__new__(SkalitzTracker)
        with self.assertRaisesRegex(TypeError, "backend_factory"):
            tracker._resolve_backend_factory()


class TestDetectorHandle(unittest.TestCase):
    def test_detector_handle_falls_back_to_backend(self):
        be = _CoreBackend()
        tracker = SkalitzTracker(max_players=1, cfg={"stereo_mode": "disabled"}, backend=be)
        try:
            self.assertIs(tracker.detector, be)
        finally:
            tracker.close()
        be2 = _CoreBackend()
        be2.detector = object()
        tracker = SkalitzTracker(max_players=1, cfg={"stereo_mode": "disabled"}, backend=be2)
        try:
            self.assertIs(tracker.detector, be2.detector)
        finally:
            tracker.close()

    def test_low_fps_switch_resyncs_the_detector_handle(self):
        class _LowFpsBackend(_CoreBackend):
            def __init__(self) -> None:
                super().__init__()
                self.low_fps_tracking = False
                self.detector = object()
                self.calls = []

            def set_low_fps_tracking(self, enabled):
                enabled = bool(enabled)
                if enabled == self.low_fps_tracking:
                    return False
                self.low_fps_tracking = enabled
                self.calls.append(enabled)
                self.detector = object()  # a switch rebuilds the landmarker
                return True

        be = _LowFpsBackend()
        tracker = SkalitzTracker(max_players=1, cfg={"stereo_mode": "disabled"}, backend=be)
        try:
            t = 100.0
            while t < 108.0:
                tracker._update_low_fps_assist(0.14, t)
                t += 0.14
            self.assertEqual(be.calls, [True])
            self.assertIs(tracker.detector, be.detector)
            # Assist switched off in the config: the backend goes back to normal thresholds at once
            tracker.cfg["low_fps_tracking_assist"] = False
            tracker._update_low_fps_assist(0.14, t)
            self.assertEqual(be.calls, [True, False])
            self.assertIs(tracker.detector, be.detector)
        finally:
            tracker.close()


class TestDuoLaneEnsure(unittest.TestCase):
    def _tracker(self, backend):
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg={"_target_fps": 60.0, "stereo_mode": "disabled"})
        tracker.slots[0].last_norm_landmarks = _dancer(0.25).norm_landmarks
        tracker.slots[1].last_norm_landmarks = _dancer(0.75).norm_landmarks
        return tracker

    def _prepare(self, tracker):
        return tracker._prepare_duo_crop_job(np.zeros((240, 320, 3), np.uint8), None, "right", None)

    def test_missing_ensure_method_means_proceed(self):
        be = _LaneBackend()
        tracker = self._tracker(be)
        try:
            job = self._prepare(tracker)
            self.assertIsNotNone(job)
            self.assertTrue(job.duo_crops)
            self.assertEqual(be.submit_calls, [0])
        finally:
            tracker.close()

    def test_ensure_false_means_no_job_and_no_submit(self):
        be = _LaneBackend()
        be._ensure_crop_lanes = lambda lanes: False
        tracker = self._tracker(be)
        try:
            self.assertIsNone(self._prepare(tracker))
            self.assertEqual(be.submit_calls, [])
        finally:
            tracker.close()

    def test_public_ensure_name_wins_over_the_private_one(self):
        be = _LaneBackend()
        asked = {"public": [], "private": []}
        be.ensure_crop_lanes = lambda n: asked["public"].append(n) or True
        be._ensure_crop_lanes = lambda n: asked["private"].append(n) or False
        tracker = self._tracker(be)
        try:
            self.assertIsNotNone(self._prepare(tracker))
            self.assertEqual(asked, {"public": [2], "private": []})
        finally:
            tracker.close()

    def test_lane_count_from_relay_worker_count(self):
        cases = [(None, 2), (0, 2), (1, 2), (3, 3), (7, 4), ("3", 3)]
        for workers, lanes in cases:
            with self.subTest(relay_worker_count=workers):
                be = _LaneBackend(relay_worker_count=workers)
                asked = []
                be._ensure_crop_lanes = lambda n, asked=asked: asked.append(n) or True
                tracker = self._tracker(be)
                try:
                    self.assertIsNotNone(self._prepare(tracker))
                    self.assertEqual(asked, [lanes])
                finally:
                    tracker.close()


class TestBgrCropLiteralTrue(unittest.TestCase):
    def test_non_true_supports_bgr_crops_uses_rgb_positional_call(self):
        from skalitz.types import RawPoseDetection

        be = mock.MagicMock()
        be.supports_bgr_crops = 1  # truthy, but not the literal True
        dets = [
            RawPoseDetection(world_landmarks=_make_world_lm(), norm_landmarks=_make_norm_lm(bw=0.25, bh=0.45))
            for _ in range(2)
        ]
        be.detect_video_crops.side_effect = lambda rgb, ts, boxes: [(dets[0], boxes[0]), (dets[1], boxes[1])]
        tracker = SkalitzTracker(max_players=2, cfg={"stereo_mode": "disabled"}, backend=be)
        try:
            tracker.slots[0].last_norm_landmarks = _make_norm_lm(cx=0.22, cy=0.52, bw=0.12, bh=0.42)
            tracker.slots[1].last_norm_landmarks = _make_norm_lm(cx=0.78, cy=0.52, bw=0.12, bh=0.42)
            tracker.associator.was_crowded = False
            tracker.process_frame_multi(np.full((480, 640, 3), 120, dtype=np.uint8))
            be.detect_video_crops.assert_called_once()
            args, kwargs = be.detect_video_crops.call_args
            self.assertEqual(len(args), 3)
            self.assertEqual(kwargs, {})
            self.assertIs(args[0], tracker._infer_rgb)
            self.assertEqual(tracker.frames_parallel_2p, 1)
        finally:
            tracker.close()


_TRACKER_CLASSES = ("SkalitzTracker", "PoseTracker")
# Tests that build a tracker with neither kwarg on purpose (file, enclosing function)
_NO_BACKEND_ON_PURPOSE = {
    ("tests/test_pose_backend_contract.py", "test_no_backend_and_no_factory_raises"),
    ("tests/test_skalitz_isolation.py", "test_tracker_without_backend_or_factory_raises"),
}


def _repo_python_files():
    """Every .py file of the repo, skipping hidden folders (.git, .claude worktrees) and build output."""
    skip = {"__pycache__", "build", "dist"}
    for path in sorted(BASE_DIR.rglob("*.py")):
        rel = path.relative_to(BASE_DIR)
        if any(part.startswith(".") or part in skip for part in rel.parts[:-1]):
            continue
        yield rel, path


def _bare_tracker_constructors():
    """(file, line, enclosing function) of each SkalitzTracker/PoseTracker call with no backend kwarg."""
    bare = []
    for rel, path in _repo_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        stack = [(tree, None)]
        while stack:
            node, func_name = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_name = node.name
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                kwargs = {k.arg for k in node.keywords}
                if name in _TRACKER_CLASSES and not kwargs & {"backend", "backend_factory", None}:
                    bare.append((rel.as_posix(), node.lineno, func_name))
            stack.extend((child, func_name) for child in ast.iter_child_nodes(node))
    return sorted(bare)


class TestEveryConstructorInjectsTheBackend(unittest.TestCase):
    def test_every_in_repo_constructor_injects_a_backend_or_factory(self):
        bare = [b for b in _bare_tracker_constructors() if (b[0], b[2]) not in _NO_BACKEND_ON_PURPOSE]
        self.assertEqual(bare, [], "pass backend= or backend_factory=pose_backends.create_pose_backend")

    def test_the_sweep_sees_the_production_constructors(self):
        found = set()
        for rel, path in _repo_python_files():
            if rel.parts[0] in ("sensor", "ui", "tools") or rel.as_posix() == "test_suite.py":
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and getattr(node.func, "id", None) in _TRACKER_CLASSES:
                        found.add(rel.as_posix())
        self.assertTrue(
            {"sensor/tracking_session.py", "tools/skalitz_studio.py", "ui/mixins/tracking_handlers.py",
             "ui/play_space_wizard.py", "tools/macos_test_kit/mac/webcam_tracker.py", "test_suite.py"} <= found,
            found,
        )


class TestRelayRingSize(unittest.TestCase):
    def test_relay_ring_size_from_worker_count(self):
        for workers, ring in ((0, 2), (7, 4)):
            with self.subTest(relay_worker_count=workers):
                tracker = SkalitzTracker(
                    max_players=1, backend=_RelayRingBackend(workers), cfg={"_target_fps": 60.0, "stereo_mode": "disabled"}
                )
                try:
                    job = tracker.prepare_relay_job(np.full((240, 320, 3), 90, np.uint8))
                    self.assertIsNotNone(job)
                    self.assertEqual(len(tracker._relay_rgb_ring), ring)
                    tracker.finalize_relay_job(job)
                finally:
                    tracker.close()


if __name__ == "__main__":
    unittest.main()
