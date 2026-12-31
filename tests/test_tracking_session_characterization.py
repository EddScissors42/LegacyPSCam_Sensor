"""
Characterization tests for `sensor.tracking_session.run_tracking_session` (camera modes).

They pin the observable behavior of the camera session (settings resolution, setup and teardown order,
preview rendering, hotkeys, exit paths, phone reference telemetry and the room calibration save) with
fake camera, tracker, overlay, pose/image workers, logger and cv2 window calls. Nothing opens a real
camera, a window, a port or a thread.
"""

from __future__ import annotations

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sensor.tracking_session as ts  # noqa: E402
# Imported before any harness run: run() patches sys.modules, which drops modules first imported inside it
from pose_backends import create_pose_backend  # noqa: E402

WINDOW = "Legacy PSCam Sensor"
ESC = 27
NO_KEY = 255


class _Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _FakeSlot:
    def __init__(self) -> None:
        self.cfg = {}
        self.body_cache = mock.MagicMock()
        self.body_cache.get_summary.return_value = {"bones_cm": {}, "learning_pct": 0}
        self.body_cache.floor_y_norm = None
        self.body_cache._floor_samples = 0
        self.calibrator = SimpleNamespace(
            stereo_baseline_z=None, camera_pitch_deg=0.0, _pitch_samples=[], _stereo_lean_z_ema=0.0
        )
        self.small_space = SimpleNamespace(notice="")


class _FakeTracker:
    def __init__(self, events) -> None:
        self.events = events
        self.slots = [_FakeSlot() for _ in range(4)]
        self.stereo_mode = "disabled"
        self.cfg = {}
        self.backend = mock.MagicMock()
        self.seg_mode = "accurate"
        self.close_raises = False

    def _effective_segmentation_mode(self):
        if isinstance(self.seg_mode, Exception):
            raise self.seg_mode
        return self.seg_mode

    def close(self) -> None:
        self.events.append("tracker.close")
        if self.close_raises:
            raise RuntimeError("close failed")


class _FakeCamera:
    def __init__(self, events, running=True, compatible=True, release_raises=False, actual=(640, 480)) -> None:
        self.events = events
        self.running = running
        self.compatible = compatible
        self.release_raises = release_raises
        self.actual_w, self.actual_h = actual
        self.orientations = []
        self.compat_kwargs = None

    def is_compatible(self, **kwargs):
        self.compat_kwargs = kwargs
        return self.compatible

    def activate_live(self) -> None:
        self.events.append("camera.activate_live")

    def set_orientation(self, deg) -> None:
        self.orientations.append(deg)

    def release(self) -> None:
        self.events.append("camera.release")
        if self.release_raises:
            raise RuntimeError("release failed")


class _FakeImageWorker:
    def __init__(self, harness, bridge, **kwargs) -> None:
        self.h = harness
        self.bridge = bridge
        self.kwargs = kwargs
        self.writes_completed = 11
        self.dropped_stale = 2
        self.write_ms_ema = 0.5
        harness.image_worker = self

    def start(self) -> None:
        self.h.events.append("image.start")
        if "image.start" in self.h.fail:
            raise self.h.fail["image.start"]

    def stop(self, timeout=None) -> None:
        self.h.events.append(("image.stop", timeout))


class _FakeGpuAux:
    def __init__(self, harness, gpu_accel, **kwargs) -> None:
        self.h = harness
        self.gpu_accel = gpu_accel
        self.kwargs = kwargs
        self.base_cap_hz = 30.0
        self.slow_threshold_ms = 9.0
        self.jobs_completed = 4
        self.cache_hits = 3
        self.gpu_ms_ema = 1.234
        harness.gpu_aux = self

    def start(self) -> None:
        self.h.events.append("gpu.start")

    def stop(self, timeout=None) -> None:
        self.h.events.append(("gpu.stop", timeout))


class _FakePoseWorker:
    def __init__(self, harness, **kwargs) -> None:
        self.h = harness
        self.kwargs = kwargs
        self.last_error = None
        self.body_observer = None
        self.body_observer_at_start = None
        self.total_frames = harness.total_frames
        self.visibility = []
        self.released = []
        self.get_calls = []
        self.recalibrations = 0
        harness.pose_worker = self

    def start(self) -> None:
        self.body_observer_at_start = self.body_observer
        self.h.events.append("pose.start")
        if "pose.start" in self.h.fail:
            raise self.h.fail["pose.start"]

    def set_preview_visibility(self, fg, bg) -> None:
        self.visibility.append((fg, bg))

    def get_latest_packet(self, last_seq):
        self.get_calls.append(last_seq)
        self.h.clock.advance(self.h.tick)
        if self.h.on_get is not None:
            self.h.on_get(self, len(self.get_calls))
        if len(self.get_calls) > 400:
            raise AssertionError("session loop did not end")
        return self.h.packets.pop(0) if self.h.packets else None

    def release_packet(self, pkt) -> None:
        self.released.append(pkt.seq)

    def request_recalibrate(self) -> None:
        self.recalibrations += 1

    def stop(self, timeout=None) -> None:
        self.h.events.append(("pose.stop", timeout))


class _FakeEvent:
    """stop_event stand-in: wait() advances both clocks so headless loops are deterministic."""

    def __init__(self, harness, preset=False, set_after_waits=None) -> None:
        self.h = harness
        self.flag = preset
        self.set_after_waits = set_after_waits
        self.waits = []

    def is_set(self) -> bool:
        return self.flag

    def set(self) -> None:
        self.flag = True

    def wait(self, timeout=None) -> bool:
        self.waits.append(timeout)
        self.h.mono.advance(1.0)
        self.h.clock.advance(float(timeout or 0.0))
        if self.set_after_waits is not None and len(self.waits) >= self.set_after_waits:
            self.flag = True
        if len(self.waits) > 400:
            raise AssertionError("headless loop did not end")
        return self.flag


def _packet(seq, fw=640, fh=480, prev_w=None, prev_h=None, tracked=True, mask=True, players=1, raw=None,
            players_px=None):
    prev_w = fw if prev_w is None else prev_w
    prev_h = fh if prev_h is None else prev_h
    if players_px is None:
        players_px = [[(10, 10)] * 25 for _ in range(players)]
    return SimpleNamespace(
        seq=seq,
        raw_frame=raw,
        display_frame=np.zeros((prev_h, prev_w, 3), dtype=np.uint8),
        display_mask=np.zeros((240, 320), dtype=np.uint8) if mask else None,
        fw=fw,
        fh=fh,
        prev_w=prev_w,
        prev_h=prev_h,
        players_px=players_px,
        players_conf=["conf"] * len(players_px),
        gesture_info={"g": seq},
        is_tracked=tracked,
        tracked_mask=1,
        kinect_joints=["kj"],
        cam_fps=30.0,
        track_fps=29.0,
        hand_speed=1.5,
        primary_calibrated=True,
        primary_tier="metric",
    )


class _Harness:
    """Runs run_tracking_session with every collaborator faked; tests tweak attributes before run()."""

    def __init__(self, cfg=None, headless=False) -> None:
        self.cfg = {"camera_mode": "webcam", "camera_index": 0, "emulate_kinect_enabled": False}
        if cfg:
            self.cfg.update(cfg)
        self.headless = headless
        self.events = []
        self.clock = _Clock(100.0)
        self.mono = _Clock(50.0)
        self.tick = 0.0
        self.on_get = None
        self.packets = []
        self.keys = []
        self.visible = []
        self.total_frames = 0
        self.cpu_count = 8
        self.minimized = False
        self.background = False
        self.hwnd = 4242
        self.window_rect = (0, 0, 640, 480)
        self.play_space_enabled = False
        self.num_threads_error = None
        self.fail = {}
        self.play_space_error = None
        self.stop_event = None
        self.prewarmed = None
        self.phone_module = types.ModuleType("sensor.phone_controller")
        self.phone_module._GLOBAL_PHONE_CTRL_SERVER = None

        self.camera = _FakeCamera(self.events)
        self.camera_kwargs = []
        self.camera_error = None
        self.tracker = _FakeTracker(self.events)
        self.tracker_kwargs = None
        self.tracker_error = None
        self.bridge = mock.MagicMock()
        self.bridge.write_empty.side_effect = lambda: self.events.append("bridge.write_empty")
        self.overlay = self._make_overlay()
        self.overlay_kwargs = None
        self.logger = mock.MagicMock()
        self.gpu = mock.MagicMock()
        self.gpu.is_opencl_aux_active = False
        self.gpu.get_telemetry_snapshot.return_value = {"active_backend": "cpu", "infer_ms_ema": 4.0}
        self.scheduler = mock.MagicMock()
        self.scheduler.get_topology_summary.return_value = "topo"
        self.scheduler.restore_current_thread.side_effect = lambda: self.events.append("scheduler.restore")
        self.monitor = mock.MagicMock()
        self.monitor.sample.return_value = (12.5, 300.0)
        self.psmove = mock.MagicMock()
        self.camera_manager = mock.MagicMock()
        self.camera_manager.enumerate_cameras.return_value = []
        self.config_manager = mock.MagicMock()
        self.config_manager.config = {"room_calibration_cache": {"saved": {"pitch_deg": 1.0}}}
        self.emulator = mock.MagicMock()
        self.emulator._running = False
        self.emulator.stop.side_effect = lambda: self.events.append("emulator.stop")
        self.emulator.start.side_effect = lambda: self.events.append("emulator.start")
        self.calibrator = mock.MagicMock()
        self.calibrator.update.return_value = None
        self.closed = 0
        self.image_worker = None
        self.pose_worker = None
        self.gpu_aux = None
        self.imshow_calls = []
        self.compose_calls = []
        self.rect_calls = 0
        self.stdout = ""

    # -- fakes -----------------------------------------------------------------------------------------
    def _make_overlay(self):
        ov = mock.MagicMock()
        ov.pip_mode = False
        ov.debug_overlay = False

        def compose(src, cw, ch, **kw):
            self.events.append("compose")
            self.compose_calls.append({"src": src, "src_copy": np.array(src), "cw": cw, "ch": ch, **kw})
            canvas = kw.get("canvas_buf")
            canvas = canvas if canvas is not None else np.zeros((ch, cw, 3), dtype=np.uint8)
            return canvas, (0, 0, cw, ch), list(kw.get("players_px") or []), {"ui": True}

        def frame_passthrough(name):
            def _draw(frame, *a, **kw):
                self.events.append(name)
                return frame
            return _draw

        def toggle_pip():
            ov.pip_mode = not ov.pip_mode
            return ov.pip_mode

        def toggle_debug():
            ov.debug_overlay = not ov.debug_overlay
            return ov.debug_overlay

        ov.compose_video_on_canvas.side_effect = compose
        ov.draw_multi_player_silhouettes.side_effect = lambda *a, **kw: self.events.append("silhouettes")
        ov.draw_skeleton.side_effect = frame_passthrough("skeleton")
        ov.draw_hud.side_effect = frame_passthrough("hud")
        ov.draw_gesture_feedback.side_effect = frame_passthrough("gesture")
        ov.draw_spatial_debug.side_effect = frame_passthrough("spatial_debug")
        ov.draw_depth_room.side_effect = lambda *a: self.events.append("room")
        ov.toggle_pip.side_effect = toggle_pip
        ov.toggle_debug.side_effect = toggle_debug
        return ov

    def _new_camera(self, **kwargs):
        self.camera_kwargs.append(kwargs)
        if self.camera_error is not None:
            raise self.camera_error
        return self.camera

    def _new_tracker(self, **kwargs):
        self.tracker_kwargs = kwargs
        if self.tracker_error is not None:
            raise self.tracker_error
        return self.tracker

    def _new_overlay(self, **kwargs):
        self.overlay_kwargs = kwargs
        if "overlay" in self.fail:
            raise self.fail["overlay"]
        return self.overlay

    def _play_space_enabled(self):
        if self.play_space_error is not None:
            raise self.play_space_error
        return self.play_space_enabled

    def _get_bridge(self):
        if "bridge" in self.fail:
            raise self.fail["bridge"]
        return self.bridge

    def _new_scheduler(self, *args, **kwargs):
        if "scheduler" in self.fail:
            raise self.fail["scheduler"]
        return self.scheduler

    def _named_window(self, *args):
        self.events.append("namedWindow")
        if "namedWindow" in self.fail:
            raise self.fail["namedWindow"]

    def _wait_key(self, _delay):
        return self.keys.pop(0) if self.keys else ESC

    def _window_prop(self, _name, _prop):
        return self.visible.pop(0) if self.visible else 1.0

    def _window_rect(self, _name):
        self.rect_calls += 1
        return self.window_rect

    def _imshow(self, name, frame):
        self.events.append("imshow")
        self.imshow_calls.append(frame)

    def _num_threads(self):
        if self.num_threads_error is not None:
            raise self.num_threads_error
        return 7

    def _on_close(self):
        self.closed += 1
        self.events.append("on_close")

    # -- run -------------------------------------------------------------------------------------------
    def run(self):
        out = io.StringIO()
        h = self
        with contextlib.ExitStack() as st:
            p = st.enter_context
            p(mock.patch.object(ts, "LatestFrameCamera", side_effect=self._new_camera))
            p(mock.patch.object(ts, "get_kinect_bridge", side_effect=self._get_bridge))
            p(mock.patch.object(ts, "set_logger_sink"))
            p(mock.patch.object(
                ts, "set_high_resolution_timer",
                side_effect=lambda enable=True: h.events.append(("timer", enable)),
            ))
            p(mock.patch.object(
                ts, "set_realtime_process_qos",
                side_effect=lambda enable=True, low_core_guard=False: h.events.append(("qos", enable, low_core_guard)),
            ))
            self.m_icon = p(mock.patch.object(ts, "apply_window_icon"))
            self.m_pip = p(mock.patch.object(ts, "apply_pip_window_state"))
            self.m_find = p(mock.patch.object(ts, "_find_window_hwnd", return_value=self.hwnd))
            p(mock.patch.object(ts, "is_window_minimized", side_effect=lambda _h: h.minimized))
            p(mock.patch.object(ts, "is_window_background", side_effect=lambda _h: h.background))
            p(mock.patch.object(ts, "CameraManager", self.camera_manager))
            p(mock.patch("skalitz.engine.tracker.PoseTracker", side_effect=self._new_tracker))
            p(mock.patch("skalitz.overlay.TrackingOverlay", side_effect=self._new_overlay))
            p(mock.patch(
                "skalitz.engine.async_pipeline.AsyncPoseWorker",
                side_effect=lambda **kw: _FakePoseWorker(h, **kw),
            ))
            p(mock.patch(
                "skalitz.engine.async_pipeline.AsyncBridgeImageWorker",
                side_effect=lambda bridge, **kw: _FakeImageWorker(h, bridge, **kw),
            ))
            p(mock.patch(
                "skalitz.engine.async_pipeline.AsyncGPUCameraWorker",
                side_effect=lambda gpu, **kw: _FakeGpuAux(h, gpu, **kw),
            ))
            p(mock.patch("skalitz.engine.async_pipeline.compute_optimal_opencv_threads", return_value=3))
            p(mock.patch("sensor.session_logger.get_session_logger", return_value=self.logger))
            p(mock.patch("skalitz.engine.gpu_accelerator.get_gpu_accelerator", return_value=self.gpu))
            self.m_sched_cls = p(mock.patch("sensor.cpu_scheduler.CpuScheduler", side_effect=self._new_scheduler))
            p(mock.patch("sensor.cpu_scheduler.ProcessResourceMonitor", return_value=self.monitor))
            p(mock.patch("sensor.psmove_shared_memory.get_psmove_bridge", return_value=self.psmove))
            self.m_clear_snap = p(mock.patch("skalitz.kinematics.body_cache.SessionBodyCache.clear_session_snapshot"))
            self.m_cm_cls = p(mock.patch("sensor.config_manager.ConfigManager", return_value=self.config_manager))
            p(mock.patch(
                "skalitz.kinematics.play_space_calibrator.play_space_calibration_enabled",
                side_effect=self._play_space_enabled,
            ))
            self.m_get_emu = p(mock.patch("sensor.kinect_emulator.get_kinect_emulator", return_value=self.emulator))
            p(mock.patch("skalitz.kinematics.energy_scale.PhoneEnergyCalibrator", return_value=self.calibrator))
            p(mock.patch.dict(sys.modules, {"sensor.phone_controller": self.phone_module}))
            self.m_named = p(mock.patch.object(ts.cv2, "namedWindow", side_effect=self._named_window))
            self.m_resize = p(mock.patch.object(ts.cv2, "resizeWindow"))
            p(mock.patch.object(ts.cv2, "imshow", side_effect=self._imshow))
            self.m_wait = p(mock.patch.object(ts.cv2, "waitKey", side_effect=self._wait_key))
            p(mock.patch.object(ts.cv2, "getWindowProperty", side_effect=self._window_prop))
            p(mock.patch.object(ts.cv2, "getWindowImageRect", side_effect=self._window_rect))
            self.m_destroy = p(mock.patch.object(
                ts.cv2, "destroyWindow", side_effect=lambda name: h.events.append("destroyWindow")
            ))
            p(mock.patch.object(ts.cv2, "setWindowProperty"))
            p(mock.patch.object(ts.cv2, "getNumThreads", side_effect=self._num_threads))
            p(mock.patch.object(
                ts.cv2, "setNumThreads", side_effect=lambda n: h.events.append(("cv2_threads", n))
            ))
            p(mock.patch.object(ts.time, "perf_counter", self.clock))
            p(mock.patch.object(ts.time, "monotonic", self.mono))
            p(mock.patch("os.cpu_count", return_value=self.cpu_count))
            p(contextlib.redirect_stdout(out))
            kwargs = {"on_close_callback": self._on_close, "stop_event": self.stop_event, "headless": self.headless}
            if self.prewarmed is not None:
                kwargs["prewarmed_camera"] = self.prewarmed
            result = ts.run_tracking_session(self.cfg, **kwargs)
        self.stdout = out.getvalue()
        return result

    # -- helpers ---------------------------------------------------------------------------------------
    def log_pairs(self):
        return [(c.args[0], c.args[1]) for c in self.logger.log_event.call_args_list]

    def subsequence(self, wanted):
        """True when `wanted` appears in self.events in this order (gaps allowed)."""
        it = iter(self.events)
        return all(any(ev == w for ev in it) for w in wanted)


def _stopped_headless(cfg=None):
    h = _Harness(cfg, headless=True)
    h.stop_event = _FakeEvent(h, preset=True)
    return h


class TestSettingsResolution(unittest.TestCase):
    def test_webcam_defaults_reach_camera_tracker_and_workers(self):
        h = _stopped_headless()
        self.assertTrue(h.run())
        self.assertEqual(h.camera_kwargs, [dict(
            camera_index=0, target_w=640, target_h=480, target_fps=30, is_pscam=False, orientation=0,
            ps4_eye="right", ps4_backend_mode="native", is_phone_cam=False,
        )])
        h.camera_manager.enumerate_cameras.assert_not_called()
        h.camera_manager.initialize_ps4_camera.assert_not_called()
        h.camera_manager.launch_pscam_tray.assert_not_called()
        tk = dict(h.tracker_kwargs)
        cfg = tk.pop("cfg")
        self.assertIs(tk.pop("backend_factory"), create_pose_backend)
        self.assertEqual(tk, dict(
            detection_confidence=0.45, smoothing_alpha=0.75, target_height_m=1.75, model_variant="full", max_players=1,
        ))
        self.assertIsNot(cfg, h.cfg)
        self.assertEqual(cfg["_room_key"], "webcam:0")
        self.assertEqual(cfg["_target_fps"], 30)
        self.assertEqual(cfg["_source_width"], 640)
        self.assertEqual(cfg["camera_mode"], "webcam")
        self.assertNotIn("_room_key", h.cfg)
        self.assertEqual(h.tracker.stereo_mode, "disabled")
        self.assertEqual(h.overlay_kwargs, {"show_hud": True})
        h.bridge.set_pose_pacing.assert_called_once_with(True)
        h.psmove.write_inactive.assert_called_once_with()
        self.assertEqual(h.image_worker.bridge, h.bridge)
        self.assertEqual(h.image_worker.kwargs, dict(
            gpu_aux_worker=None, thread_init_cb=h.scheduler.configure_current_thread, bgra_fps_cap=0.0,
            silhouette_process=True, max_players=1,
        ))
        self.assertEqual(h.pose_worker.kwargs, dict(
            camera=h.camera, tracker=h.tracker, bridge=h.bridge, image_worker=h.image_worker,
            gesture_detector=h.pose_worker.kwargs["gesture_detector"], session_logger=h.logger, gpu_accel=h.gpu,
            ps4_eye="right", max_players=1, stop_event=h.stop_event, gpu_aux_worker=None, enable_1p_relay=False,
            thread_init_cb=h.scheduler.configure_current_thread, relay_workers=2, silhouette_hz=30.0, fps_cap=30.0,
        ))
        self.assertIsInstance(h.pose_worker.kwargs["gesture_detector"], ts.ArmRaiseGestureDetector)
        h.tracker.backend.set_relay_worker_count.assert_not_called()

    def test_setup_side_effect_order(self):
        h = _stopped_headless()
        h.run()
        self.assertEqual(h.events[:5], [("timer", True), ("qos", True, False), ("cv2_threads", 3), "image.start", "pose.start"])
        h.m_sched_cls.assert_called_once()
        h.scheduler.configure_current_thread.assert_called_once_with("preview")
        h.m_clear_snap.assert_called_once_with()
        h.m_named.assert_not_called()
        h.m_icon.assert_not_called()

    def test_custom_settings_and_eye_normalization(self):
        h = _stopped_headless({
            "webcam_preset": "1280x720 @ 60 FPS", "smoothing_alpha": 0.5, "detection_confidence": 0.6,
            "target_height_m": 1.6, "show_hud": False, "camera_orientation": "90", "ps4_eye": " LEFT ",
            "ps4_camera_backend": " PSCam4Win ", "webcam_players": 2, "body_output_pacing": False,
            "silhouette_process_enabled": False,
        })
        h.run()
        kw = h.camera_kwargs[0]
        self.assertEqual((kw["target_w"], kw["target_h"], kw["target_fps"]), (1280, 720, 60))
        self.assertEqual((kw["orientation"], kw["ps4_eye"], kw["ps4_backend_mode"]), (90, "left", "pscam4win"))
        self.assertEqual(h.tracker_kwargs["max_players"], 2)
        self.assertEqual(h.tracker_kwargs["smoothing_alpha"], 0.5)
        self.assertEqual(h.tracker_kwargs["detection_confidence"], 0.6)
        self.assertEqual(h.tracker_kwargs["target_height_m"], 1.6)
        self.assertEqual(h.overlay_kwargs, {"show_hud": False})
        h.bridge.set_pose_pacing.assert_called_once_with(False)
        self.assertFalse(h.image_worker.kwargs["silhouette_process"])
        self.assertIn("[PERF]", h.stdout)
        # webcam never touches the PS4 camera bring-up even with a pscam4win backend configured
        h.camera_manager.launch_pscam_tray.assert_not_called()
        h.camera_manager.initialize_ps4_camera.assert_not_called()

    def test_bogus_eye_falls_back_to_right(self):
        h = _stopped_headless({"ps4_eye": "bogus"})
        h.run()
        self.assertEqual(h.camera_kwargs[0]["ps4_eye"], "right")
        self.assertEqual(h.pose_worker.kwargs["ps4_eye"], "right")

    def test_pscam_native_auto_index_stereo_and_relay(self):
        h = _stopped_headless({"camera_mode": "pscam", "camera_index": -1, "ps4_eye": "LEFT"})
        h.camera_manager.enumerate_cameras.return_value = [
            SimpleNamespace(index=3, is_pscam=False), SimpleNamespace(index=5, is_pscam=True),
        ]
        h.run()
        kw = h.camera_kwargs[0]
        self.assertEqual(kw["camera_index"], 5)
        self.assertEqual((kw["target_w"], kw["target_h"], kw["target_fps"]), (1280, 800, 60))
        self.assertTrue(kw["is_pscam"])
        self.assertEqual(kw["ps4_eye"], "left")
        h.camera_manager.initialize_ps4_camera.assert_called_once_with()
        h.camera_manager.launch_pscam_tray.assert_not_called()
        self.assertEqual(h.tracker.stereo_mode, "sparse_metric")
        self.assertEqual(h.tracker_kwargs["max_players"], 4)
        self.assertEqual(h.tracker_kwargs["cfg"]["_room_key"], "pscam:5")
        self.assertTrue(h.pose_worker.kwargs["enable_1p_relay"])
        h.tracker.backend.set_relay_worker_count.assert_called_once_with(2)
        init = h.tracker.backend.set_relay_thread_init.call_args.args[0]
        h.scheduler.configure_current_thread.reset_mock()
        init(0)
        init(1)
        init(2)
        self.assertEqual(
            [c.args[0] for c in h.scheduler.configure_current_thread.call_args_list], ["relay_a", "relay_b", "relay_a"]
        )
        self.assertIn("PS4 Backend: native | Eye: left", h.stdout)

    def test_pscam_stereo_mode_kept_when_already_set(self):
        h = _stopped_headless({"camera_mode": "pscam"})
        h.tracker.stereo_mode = "dense"
        h.run()
        self.assertEqual(h.tracker.stereo_mode, "dense")

    def test_pscam4win_launches_tray_only_when_installed_and_not_running(self):
        for installed, running, launched in ((True, False, True), (True, True, False), (False, False, False)):
            with self.subTest(installed=installed, running=running):
                h = _stopped_headless({"camera_mode": "pscam", "ps4_camera_backend": "pscam4win"})
                h.camera_manager.is_legacy_pscam4win_installed.return_value = installed
                h.camera_manager.is_legacy_pscam4win_running.return_value = running
                h.run()
                self.assertEqual(h.camera_manager.launch_pscam_tray.called, launched)
                h.camera_manager.initialize_ps4_camera.assert_not_called()

    def test_auto_index_fallbacks(self):
        cases = (
            ("pscam", [SimpleNamespace(index=2, is_pscam=False)], 2),
            ("webcam", [SimpleNamespace(index=7, is_pscam=True), SimpleNamespace(index=1, is_pscam=False)], 7),
            ("webcam", [], 0),
        )
        for mode, cams, expected in cases:
            with self.subTest(mode=mode, cams=len(cams)):
                h = _stopped_headless({"camera_mode": mode, "camera_index": -1})
                h.camera_manager.enumerate_cameras.return_value = cams
                h.run()
                self.assertEqual(h.camera_kwargs[0]["camera_index"], expected)

    def test_phone_cam_keeps_negative_index_and_its_preset(self):
        h = _stopped_headless({"camera_mode": "phone_cam", "camera_index": -1, "phone_cam_preset": "1280x720 @ 30 FPS"})
        h.run()
        h.camera_manager.enumerate_cameras.assert_not_called()
        kw = h.camera_kwargs[0]
        self.assertEqual(kw["camera_index"], -1)
        self.assertTrue(kw["is_phone_cam"])
        self.assertFalse(kw["is_pscam"])
        self.assertEqual((kw["target_w"], kw["target_h"]), (1280, 720))
        self.assertEqual(h.tracker_kwargs["cfg"]["_room_key"], "phone_cam:-1")
        self.assertEqual(h.tracker_kwargs["max_players"], 1)
        self.assertIn("Camera: WebApp", h.stdout)

    def test_low_end_mode_caps(self):
        h = _stopped_headless({"low_end_mode": True, "webcam_preset": "640x480 @ 60 FPS"})
        h.run()
        self.assertIn(("qos", True, True), h.events)
        self.assertEqual(h.image_worker.kwargs["bgra_fps_cap"], 12.0)
        self.assertFalse(h.pose_worker.kwargs["enable_1p_relay"])
        h.m_sched_cls.assert_called_once()

    def test_low_core_guard_on_small_cpus(self):
        h = _stopped_headless({"webcam_preset": "640x480 @ 60 FPS"})
        h.cpu_count = 4
        h.run()
        self.assertIn(("qos", True, True), h.events)
        self.assertFalse(h.pose_worker.kwargs["enable_1p_relay"])

    def test_relay_needs_60fps_six_cores_and_setting(self):
        cases = (
            ({"webcam_preset": "640x480 @ 60 FPS"}, 8, True),
            ({"webcam_preset": "640x480 @ 60 FPS"}, 6, True),
            ({"webcam_preset": "640x480 @ 60 FPS"}, 5, False),
            ({"webcam_preset": "640x480 @ 60 FPS", "relay_1p_enabled": False}, 8, False),
            ({"webcam_preset": "640x480 @ 30 FPS"}, 8, False),
        )
        for cfg, cores, expected in cases:
            with self.subTest(cfg=cfg, cores=cores):
                h = _stopped_headless(cfg)
                h.cpu_count = cores
                h.run()
                self.assertEqual(h.pose_worker.kwargs["enable_1p_relay"], expected)
                self.assertEqual(h.tracker.backend.set_relay_worker_count.called, expected)

    def test_ipc_caps_table(self):
        cases = (
            ({}, 30.0, 0.0, 30.0),
            ({"tracking_fps_cap": 500}, 120.0, 0.0, 30.0),
            ({"tracking_fps_cap": None}, 0.0, 0.0, 30.0),
            ({"tracking_fps_cap": -5}, 0.0, 0.0, 30.0),
            ({"ipc_silhouette_hz": 100}, 30.0, 30.0, 60.0),
            ({"ipc_silhouette_hz": 0}, 30.0, 30.0, 0.0),
            ({"ipc_silhouette_hz": 20, "ipc_bgra_fps_cap": 15}, 30.0, 15.0, 20.0),
            ({"ipc_bgra_fps_cap": -3, "ipc_silhouette_hz": 0}, 30.0, 0.0, 0.0),
            ({"low_end_mode": True, "ipc_silhouette_hz": 10}, 30.0, 0.0, 10.0),
            ({"low_end_mode": True}, 30.0, 12.0, 30.0),
        )
        for cfg, fps_cap, bgra, sil in cases:
            with self.subTest(cfg=cfg):
                h = _stopped_headless(cfg)
                h.run()
                self.assertEqual(h.pose_worker.kwargs["fps_cap"], fps_cap)
                self.assertEqual(h.image_worker.kwargs["bgra_fps_cap"], bgra)
                self.assertEqual(h.pose_worker.kwargs["silhouette_hz"], sil)


class TestCameraAcquisition(unittest.TestCase):
    def test_compatible_running_prewarmed_camera_is_adopted(self):
        h = _stopped_headless()
        pre = _FakeCamera(h.events)
        h.prewarmed = pre
        h.run()
        self.assertEqual(h.camera_kwargs, [])
        self.assertIn("camera.activate_live", h.events)
        self.assertEqual(pre.compat_kwargs, dict(
            camera_index=0, target_w=640, target_h=480, target_fps=30, is_pscam=False, orientation=0,
            ps4_eye="right", ps4_backend_mode="native", is_phone_cam=False,
        ))
        self.assertIs(h.pose_worker.kwargs["camera"], pre)
        self.assertEqual(h.events.count("camera.release"), 1)  # released once, at teardown

    def test_prewarmed_without_is_compatible_is_adopted(self):
        h = _stopped_headless()
        pre = mock.MagicMock(spec=["running", "activate_live", "release", "actual_w", "actual_h"])
        pre.running = True
        pre.actual_w, pre.actual_h = 640, 480
        h.prewarmed = pre
        h.run()
        pre.activate_live.assert_called_once_with()
        self.assertEqual(h.camera_kwargs, [])

    def test_incompatible_or_stopped_prewarmed_camera_is_released_and_replaced(self):
        for running, compatible, raises in ((True, False, False), (False, True, False), (True, False, True)):
            with self.subTest(running=running, compatible=compatible, raises=raises):
                h = _stopped_headless()
                pre = mock.MagicMock()
                pre.running = running
                pre.is_compatible.return_value = compatible
                if raises:
                    pre.release.side_effect = RuntimeError("x")
                h.prewarmed = pre
                self.assertTrue(h.run())
                pre.release.assert_called_once_with()
                pre.activate_live.assert_not_called()
                self.assertEqual(len(h.camera_kwargs), 1)
                self.assertIs(h.pose_worker.kwargs["camera"], h.camera)

    def test_camera_ctor_failure_runs_early_cleanup(self):
        h = _Harness()
        h.camera_error = RuntimeError("no camera")
        self.assertFalse(h.run())
        self.assertEqual(h.events, [
            ("timer", True), ("qos", True, False), ("cv2_threads", 3),
            ("cv2_threads", 7), ("qos", False, False), ("timer", False),
            "bridge.write_empty", "on_close",
        ])
        self.assertIn("[ERROR] Failed to start camera: no camera", h.stdout)
        self.assertIsNone(h.tracker_kwargs)
        self.assertIsNone(h.pose_worker)

    def test_tracker_ctor_failure_releases_camera_before_bridge(self):
        h = _Harness()
        h.tracker_error = RuntimeError("no model")
        self.assertFalse(h.run())
        self.assertEqual(h.events, [
            ("timer", True), ("qos", True, False), ("cv2_threads", 3),
            ("cv2_threads", 7), ("qos", False, False), ("timer", False),
            "camera.release", "bridge.write_empty", "on_close",
        ])
        self.assertIn("[ERROR] Failed to start the pose tracker: no model", h.stdout)
        self.assertIsNone(h.overlay_kwargs)
        self.assertIsNone(h.pose_worker)
        h.m_destroy.assert_not_called()

    def test_tracker_failure_swallows_camera_release_error(self):
        h = _Harness()
        h.camera.release_raises = True
        h.tracker_error = RuntimeError("no model")
        self.assertFalse(h.run())
        self.assertEqual(h.closed, 1)
        self.assertIn("bridge.write_empty", h.events)

    def test_early_cleanup_skips_thread_restore_when_get_num_threads_fails(self):
        h = _Harness()
        h.camera_error = RuntimeError("no camera")
        h.num_threads_error = RuntimeError("cv2")
        self.assertFalse(h.run())
        self.assertEqual(h.events, [
            ("timer", True), ("qos", True, False), ("qos", False, False), ("timer", False),
            "bridge.write_empty", "on_close",
        ])

    def test_emulator_started_locally_is_stopped_at_teardown(self):
        h = _stopped_headless({"emulate_kinect_enabled": True})
        h.emulator._running = False
        h.run()
        h.m_get_emu.assert_called_once_with(h.cfg)
        self.assertTrue(h.emulator.enabled)
        self.assertEqual(h.events.count("emulator.start"), 1)
        self.assertTrue(h.subsequence(["emulator.start", "emulator.stop", "bridge.write_empty", "camera.release"]))

    def test_emulator_already_running_is_left_running(self):
        h = _stopped_headless({"emulate_kinect_enabled": True})
        h.emulator._running = True
        h.run()
        self.assertEqual(h.events.count("emulator.start"), 1)
        self.assertNotIn("emulator.stop", h.events)

    def test_emulator_started_locally_is_stopped_on_early_failure(self):
        h = _Harness({"emulate_kinect_enabled": True})
        h.tracker_error = RuntimeError("no model")
        h.run()
        self.assertEqual(
            h.events[-5:], [("timer", False), "emulator.stop", "camera.release", "bridge.write_empty", "on_close"]
        )


class TestPreviewWindowAndHotkeys(unittest.TestCase):
    def test_window_created_with_icon_and_hwnd(self):
        h = _Harness()
        h.run()
        h.m_named.assert_called_once_with(WINDOW, ts.cv2.WINDOW_NORMAL | ts.cv2.WINDOW_GUI_EXPANDED)
        self.assertEqual(h.m_resize.call_args_list[0], mock.call(WINDOW, 640, 480))
        h.m_icon.assert_called_once_with(WINDOW)
        h.m_find.assert_called_with(WINDOW)

    def test_hwnd_looked_up_again_while_missing(self):
        h = _Harness()
        h.hwnd = None
        h.keys = [NO_KEY, NO_KEY]
        h.run()
        # once at window creation, then once per preview iteration while the handle is still missing
        self.assertEqual(h.m_find.call_count, 1 + 3)

    def test_hotkeys(self):
        h = _Harness()
        h.packets = [_packet(1, fw=1280, fh=720)]
        h.keys = [ord("o"), ord("O"), ord("c"), ord("h"), ord("d"), ord("p"), ESC]
        self.assertTrue(h.run())
        self.assertEqual(h.camera.orientations, [90, 180])
        self.assertEqual(h.pose_worker.recalibrations, 3)  # [C], and each turn of the picture
        self.assertEqual(h.tracker.cfg["camera_orientation"], 180)  # the tracker pairs the PS4 lenses by it
        h.overlay.toggle_hud.assert_called_once_with()
        h.overlay.toggle_debug.assert_called_once_with()
        h.overlay.toggle_pip.assert_called_once_with()
        # normal window size was refitted to the 1280x720 packet: the hotkey sees the late-bound value
        h.m_pip.assert_called_once_with(WINDOW, True, 1280, 720, (1280, 720))
        self.assertEqual(len(h.pose_worker.get_calls), 7)
        self.assertIn("Camera orientation toggled to: 90", h.stdout)
        self.assertIn("Exit requested by user.", h.stdout)
        self.assertEqual(h.closed, 1)

    def test_orientation_wraps_and_starts_from_config(self):
        h = _Harness({"camera_orientation": 270})
        h.keys = [ord("o"), ord("o"), ESC]
        h.run()
        self.assertEqual(h.camera.orientations, [0, 90])

    def test_q_and_capital_q_exit(self):
        for key in (ord("q"), ord("Q"), ESC):
            with self.subTest(key=key):
                h = _Harness()
                h.keys = [key]
                self.assertTrue(h.run())
                self.assertEqual(len(h.pose_worker.get_calls), 1)

    def test_unknown_key_does_nothing(self):
        h = _Harness()
        h.keys = [ord("z"), NO_KEY, ESC]
        h.run()
        self.assertEqual(len(h.pose_worker.get_calls), 3)
        h.overlay.toggle_hud.assert_not_called()

    def test_pip_off_resets_canvas_probe(self):
        h = _Harness()
        h.tick = 0.01
        h.packets = [_packet(1), None, None, _packet(2)]
        h.keys = [NO_KEY, ord("p"), ord("p"), NO_KEY, ESC]
        h.run()
        # probe on the first packet, then again right after PiP was switched off (well inside 0.25 s)
        self.assertEqual(h.rect_calls, 2)

    def test_pip_on_keeps_canvas_probe_timer(self):
        h = _Harness()
        h.tick = 0.01
        h.packets = [_packet(1), None, None, _packet(2)]
        h.keys = [NO_KEY, ord("d"), ord("d"), NO_KEY, ESC]
        h.run()
        self.assertEqual(h.rect_calls, 1)


class TestRendering(unittest.TestCase):
    def test_full_render_order_and_kwargs(self):
        h = _Harness()
        h.overlay.debug_overlay = True
        h.packets = [_packet(1)]
        h.keys = [ESC]
        h.run()
        render = [e for e in h.events if e in (
            "compose", "room", "silhouettes", "skeleton", "hud", "gesture", "spatial_debug", "imshow")]
        self.assertEqual(render, ["compose", "room", "silhouettes", "skeleton", "hud", "gesture", "spatial_debug", "imshow"])
        sil = h.overlay.draw_multi_player_silhouettes.call_args
        self.assertFalse(sil.kwargs["pixelated"])
        sk = h.overlay.draw_skeleton.call_args
        self.assertEqual(sk.kwargs, dict(
            player_idx=0, show_badge=False, joint_conf="conf",
        ))
        hud = dict(h.overlay.draw_hud.call_args.kwargs)
        self.assertEqual(hud, dict(
            camera_info_str="Webcam (640x480)", is_tracked=True, cam_fps=30.0, track_fps=29.0, is_calibrated=True,
            calibration_tier="metric", max_players=1, tracked_mask=1, phone_portrait_warning=False,
            kinect_emu_status=None, small_space_notice=None,
        ))
        self.assertEqual(h.overlay.draw_gesture_feedback.call_args.args[1], {"ui": True})
        self.assertEqual(h.overlay.draw_gesture_feedback.call_args.kwargs, {"max_players": 1})
        dbg = h.overlay.draw_spatial_debug.call_args.kwargs
        self.assertEqual(dbg["depth_source"], "MONO-SCALE")
        self.assertEqual((dbg["cpu_usage_pct"], dbg["ram_usage_mb"]), (12.5, 300.0))
        self.assertEqual(dbg["kinect_joints"], ["kj"])
        self.assertFalse(dbg["pip_mode"])
        cc = h.compose_calls[0]
        self.assertEqual(dbg["video_rect"], (0, 0, cc["cw"], cc["ch"]))
        self.assertEqual(cc["src_size"], (640, 480))
        self.assertEqual(cc["gesture_src_size"], (640, 480))
        self.assertEqual(cc["gesture_info"], {"g": 1})
        self.assertIs(cc["canvas_buf"].dtype, np.dtype(np.uint8))
        self.assertEqual(cc["canvas_buf"].shape, (cc["ch"], cc["cw"], 3))
        self.assertEqual(h.pose_worker.released, [1])
        self.assertEqual(h.pose_worker.get_calls, [-1])

    def test_rendered_seq_feeds_next_poll(self):
        h = _Harness()
        h.packets = [_packet(4), None, _packet(9)]
        h.keys = [NO_KEY, NO_KEY, NO_KEY, ESC]
        h.run()
        self.assertEqual(h.pose_worker.get_calls, [-1, 4, 4, 9])
        self.assertEqual(h.pose_worker.released, [4, 9])

    def test_fast_segmentation_pixelates_silhouette(self):
        for mode, expected in (("fast", True), ("accurate", False), (RuntimeError("x"), False)):
            with self.subTest(mode=mode):
                h = _Harness()
                h.tracker.seg_mode = mode
                h.packets = [_packet(1)]
                h.run()
                self.assertEqual(h.overlay.draw_multi_player_silhouettes.call_args.kwargs["pixelated"], expected)

    def test_silhouette_skipped_when_untracked_or_no_mask(self):
        for pkt in (_packet(1, tracked=False), _packet(1, mask=False)):
            h = _Harness()
            h.packets = [pkt]
            h.run()
            h.overlay.draw_multi_player_silhouettes.assert_not_called()
            self.assertIn("hud", h.events)

    def test_pip_mode_skips_hud_but_keeps_debug(self):
        h = _Harness()
        h.overlay.pip_mode = True
        h.overlay.debug_overlay = True
        h.background = True  # PiP counts as foreground even behind the game
        h.packets = [_packet(1)]
        h.run()
        render = [e for e in h.events if e in ("compose", "skeleton", "hud", "gesture", "spatial_debug", "imshow")]
        self.assertEqual(render, ["compose", "skeleton", "spatial_debug", "imshow"])
        self.assertTrue(h.overlay.draw_spatial_debug.call_args.kwargs["pip_mode"])
        self.assertEqual(h.pose_worker.visibility[0], (True, False))
        # in PiP the window is not refitted to the frame
        self.assertEqual(h.m_resize.call_count, 1)

    def test_two_player_badges_and_empty_players(self):
        h = _Harness({"webcam_players": 2})
        h.packets = [_packet(1, players_px=[[], [(1, 1)] * 25, [(2, 2)] * 25])]
        h.run()
        calls = h.overlay.draw_skeleton.call_args_list
        self.assertEqual([c.kwargs["player_idx"] for c in calls], [1, 2])
        self.assertEqual([c.kwargs["show_badge"] for c in calls], [True, True])
        self.assertEqual(h.overlay.draw_hud.call_args.kwargs["max_players"], 2)

    def test_hud_small_space_notice_and_emulator_status(self):
        h = _Harness({"small_space_assist_enabled": True, "emulate_kinect_enabled": True})
        h.emulator.get_status.return_value = {"emu": 1}
        h.tracker.slots[0].small_space.notice = "Step back"
        h.packets = [_packet(1)]
        h.run()
        hud = h.overlay.draw_hud.call_args.kwargs
        self.assertEqual(hud["small_space_notice"], "Step back")
        self.assertEqual(hud["kinect_emu_status"], {"emu": 1})

    def test_hud_small_space_notice_empty_when_no_slot_notice(self):
        h = _Harness({"small_space_assist_enabled": True})
        h.packets = [_packet(1)]
        h.run()
        self.assertEqual(h.overlay.draw_hud.call_args.kwargs["small_space_notice"], "")

    def test_phone_portrait_warning_and_labels(self):
        h = _Harness({"camera_mode": "phone_cam"})
        h.camera.actual_w, h.camera.actual_h = 480, 640
        h.packets = [_packet(1, fw=480, fh=640)]
        h.run()
        hud = h.overlay.draw_hud.call_args.kwargs
        self.assertTrue(hud["phone_portrait_warning"])
        self.assertEqual(hud["camera_info_str"], "Phone Camera (480x640)")

    def test_pscam_label_and_stereo_debug_source(self):
        h = _Harness({"camera_mode": "pscam"})
        h.camera.actual_w, h.camera.actual_h = 1280, 800
        h.overlay.debug_overlay = True
        h.tracker.slots[0].calibrator.stereo_baseline_z = 2.1
        h.packets = [_packet(1, fw=1280, fh=800, prev_w=640, prev_h=400)]
        h.run()
        self.assertEqual(h.overlay.draw_hud.call_args.kwargs["camera_info_str"], "PS Camera (1280x800)")
        self.assertEqual(h.overlay.draw_spatial_debug.call_args.kwargs["depth_source"], "STEREO")
        self.assertEqual([c.kwargs["show_badge"] for c in h.overlay.draw_skeleton.call_args_list], [True])

    def test_background_thumbnail_throttle(self):
        h = _Harness()
        h.background = True
        h.tick = 0.5
        h.packets = [_packet(i) for i in range(1, 9)]
        h.keys = [NO_KEY] * 8 + [ESC]
        h.run()
        h.overlay.compose_video_on_canvas.assert_not_called()
        self.assertEqual(len(h.imshow_calls), 2)
        self.assertEqual(h.pose_worker.visibility[:6], [
            (False, True), (False, False), (False, False), (False, False), (False, True), (False, False),
        ])
        self.assertEqual(h.pose_worker.released, list(range(1, 9)))

    def test_minimized_window_renders_nothing(self):
        h = _Harness()
        h.minimized = True
        h.packets = [_packet(1), _packet(2)]
        h.keys = [NO_KEY, NO_KEY, ESC]
        h.run()
        self.assertEqual(h.imshow_calls, [])
        self.assertEqual(set(h.pose_worker.visibility), {(False, False)})
        self.assertEqual(h.pose_worker.released, [1, 2])

    def test_eco_mode_throttles_foreground_preview(self):
        h = _Harness({"low_end_mode": True})
        h.tick = 0.04
        h.packets = [_packet(i) for i in range(1, 11)]
        h.keys = [NO_KEY] * 10 + [ESC]
        h.run()
        self.assertEqual(len(h.imshow_calls), 4)
        self.assertEqual(h.overlay.compose_video_on_canvas.call_count, 4)

    def test_missing_display_frame_renders_nothing(self):
        h = _Harness()
        pkt = _packet(1)
        pkt.display_frame = None
        h.packets = [pkt]
        h.run()
        self.assertEqual(h.imshow_calls, [])
        self.assertEqual(h.pose_worker.released, [1])

    def test_hd_flip_source_reuses_buffer(self):
        h = _Harness({"camera_mode": "pscam"})
        h.window_rect = (0, 0, 1280, 800)
        rng = np.random.default_rng(1)
        raw1 = rng.integers(0, 255, (800, 1280, 3), dtype=np.uint8)
        raw2 = rng.integers(0, 255, (800, 1280, 3), dtype=np.uint8)
        h.packets = [
            _packet(1, fw=1280, fh=800, prev_w=640, prev_h=400, raw=raw1),
            _packet(2, fw=1280, fh=800, prev_w=640, prev_h=400, raw=raw2),
        ]
        h.keys = [NO_KEY, NO_KEY, ESC]
        h.run()
        c1, c2 = h.compose_calls
        self.assertGreater(c1["cw"], 640)
        self.assertTrue(np.array_equal(c1["src_copy"], ts.cv2.flip(raw1, 1)))
        self.assertTrue(np.array_equal(c2["src_copy"], ts.cv2.flip(raw2, 1)))
        self.assertIs(c1["src"], c2["src"])
        self.assertIs(c1["canvas_buf"], c2["canvas_buf"])

    def test_preview_source_is_display_frame_without_hd_raw(self):
        h = _Harness()
        pkt = _packet(1, fw=1280, fh=800, prev_w=640, prev_h=400, raw=None)
        h.window_rect = (0, 0, 1280, 800)
        h.packets = [pkt]
        h.run()
        self.assertIs(h.compose_calls[0]["src"], pkt.display_frame)

    def test_canvas_probe_interval_and_refit_on_dims_change(self):
        h = _Harness()
        h.tick = 0.1
        h.window_rect = (0, 0, 1000, 600)
        h.packets = [_packet(i) for i in range(1, 7)] + [_packet(7, fw=1280, fh=720)]
        h.keys = [NO_KEY] * 7 + [ESC]
        h.run()
        self.assertEqual(h.rect_calls, 3)
        self.assertEqual(h.m_resize.call_args_list, [
            mock.call(WINDOW, 640, 480), mock.call(WINDOW, 640, 480), mock.call(WINDOW, 1280, 720),
        ])
        from skalitz.overlay import compute_ui_canvas_size
        self.assertEqual((h.compose_calls[0]["cw"], h.compose_calls[0]["ch"]), compute_ui_canvas_size(1000, 600))

    def test_small_window_rect_keeps_fitted_canvas(self):
        h = _Harness()
        h.window_rect = (0, 0, 50, 50)
        h.packets = [_packet(1)]
        h.run()
        from skalitz.overlay import compute_ui_canvas_size
        self.assertEqual((h.compose_calls[0]["cw"], h.compose_calls[0]["ch"]), compute_ui_canvas_size(640, 480))


class TestExitPaths(unittest.TestCase):
    def test_window_closed_without_packet(self):
        h = _Harness()
        h.keys = [NO_KEY] * 10
        h.visible = [1.0, 0.0]
        self.assertTrue(h.run())
        self.assertEqual(len(h.pose_worker.get_calls), 2)
        self.assertEqual(h.closed, 1)

    def test_window_closed_after_packet(self):
        h = _Harness()
        h.packets = [_packet(1), _packet(2), _packet(3)]
        h.keys = [NO_KEY] * 10
        h.visible = [1.0, 0.0]
        self.assertTrue(h.run())
        self.assertEqual(h.pose_worker.released, [1, 2])

    def test_stop_event_ends_session(self):
        h = _Harness()
        h.stop_event = _FakeEvent(h)
        h.keys = [NO_KEY] * 10

        def on_get(worker, n):
            if n == 3:
                h.stop_event.set()

        h.on_get = on_get
        self.assertTrue(h.run())
        self.assertEqual(len(h.pose_worker.get_calls), 3)

    def test_headless_waits_on_stop_event_and_hides_preview(self):
        h = _Harness(headless=True)
        h.stop_event = _FakeEvent(h, set_after_waits=3)
        self.assertTrue(h.run())
        self.assertEqual(h.stop_event.waits, [0.05, 0.05, 0.05])
        self.assertEqual(h.pose_worker.visibility, [(False, False)] * 3)
        self.assertEqual(h.pose_worker.get_calls, [])
        h.m_wait.assert_not_called()
        self.assertEqual(h.imshow_calls, [])
        # the window is still destroyed (no-op) at teardown
        h.m_destroy.assert_called_once_with(WINDOW)

    def test_pose_worker_error_is_logged_and_session_returns_true(self):
        h = _Harness()
        h.keys = [NO_KEY] * 10

        def on_get(worker, n):
            worker.last_error = RuntimeError("pose died")

        h.on_get = on_get
        self.assertTrue(h.run())
        self.assertEqual(len(h.pose_worker.get_calls), 1)
        errors = [c for c in h.logger.log_event.call_args_list if c.args[:2] == ("ERROR", "TRACKING")]
        self.assertEqual(len(errors), 1)
        self.assertIn("Exception in tracking loop: pose died", errors[0].args[2])
        self.assertIn("[ERROR] Exception in tracking loop: pose died", h.stdout)
        self.assertEqual(h.closed, 1)
        self.assertIn("tracker.close", h.events)

    def test_render_error_still_releases_packet(self):
        h = _Harness()
        h.overlay.draw_hud.side_effect = RuntimeError("hud")
        h.packets = [_packet(1)]
        self.assertTrue(h.run())
        self.assertEqual(h.pose_worker.released, [1])
        self.assertEqual(h.closed, 1)

    def test_phone_cam_grace_window(self):
        h = _Harness({"camera_mode": "phone_cam"}, headless=True)
        h.stop_event = _FakeEvent(h)
        script = [False, False, True] + [False] * 20
        reads = []

        class _Srv:
            @property
            def is_client_connected(self):
                reads.append(1)
                return script.pop(0)

        h.camera.phone_cam_server = _Srv()
        self.assertTrue(h.run())
        self.assertEqual(len(reads), 10)
        self.assertEqual(len(h.stop_event.waits), 9)
        self.assertEqual(h.stdout.count("Smartphone link interrupted"), 2)
        self.assertEqual(h.stdout.count("reconnected seamlessly"), 1)
        self.assertEqual(h.stdout.count("grace window expired"), 1)

    def test_phone_cam_without_server_never_expires(self):
        h = _Harness({"camera_mode": "phone_cam"}, headless=True)
        h.stop_event = _FakeEvent(h, set_after_waits=12)
        h.camera.phone_cam_server = None
        h.run()
        self.assertEqual(len(h.stop_event.waits), 12)


class TestTeardown(unittest.TestCase):
    def test_teardown_order(self):
        h = _Harness()
        h.keys = [ESC]
        h.run()
        start = h.events.index(("pose.stop", 2.0))
        self.assertEqual(h.events[start:], [
            ("pose.stop", 2.0), ("image.stop", 1.5), ("cv2_threads", 7), "scheduler.restore",
            ("qos", False, False), ("timer", False), "bridge.write_empty", "camera.release", "tracker.close",
            "destroyWindow", "on_close",
        ])
        self.assertIn("[INFO] Tracking session ended.", h.stdout)

    def test_teardown_with_gpu_aux_worker(self):
        h = _stopped_headless()
        h.gpu.is_opencl_aux_active = True
        h.run()
        aux = h.gpu_aux
        self.assertIs(aux.gpu_accel, h.gpu)
        self.assertEqual(aux.kwargs, dict(session_logger=h.logger, thread_init_cb=h.scheduler.configure_current_thread))
        self.assertIs(h.image_worker.kwargs["gpu_aux_worker"], aux)
        self.assertIs(h.pose_worker.kwargs["gpu_aux_worker"], aux)
        self.assertTrue(h.subsequence(["gpu.start", "image.start", "pose.start"]))
        self.assertTrue(h.subsequence([("pose.stop", 2.0), ("image.stop", 1.5), ("gpu.stop", 1.5)]))
        self.assertIn(("INFO", "GPU-AUX"), h.log_pairs())
        payload = h.logger.stop_telemetry_tracking.call_args.args[0]
        self.assertEqual((payload["gpu_aux_jobs"], payload["gpu_aux_hits"], payload["gpu_aux_ema_ms"]), (4, 3, 1.23))

    def test_worker_stop_errors_are_swallowed(self):
        h2 = _stopped_headless()

        def boom(timeout=None):
            raise RuntimeError("stop")

        orig_pose_init = _FakePoseWorker.__init__

        def pose_init(self, harness, **kw):
            orig_pose_init(self, harness, **kw)
            self.stop = boom

        with mock.patch.object(_FakePoseWorker, "__init__", pose_init):
            self.assertTrue(h2.run())
        self.assertEqual(h2.closed, 1)
        self.assertIn(("image.stop", 1.5), h2.events)

    def test_telemetry_payload(self):
        h = _stopped_headless()
        h.total_frames = 90
        h.run()
        payload = h.logger.stop_telemetry_tracking.call_args.args[0]
        self.assertEqual(set(payload), {
            "duration_s", "total_frames", "preview_frames", "avg_fps", "cv2_threads", "ipc_img_writes",
            "ipc_bgra_writes", "ipc_mask_only_writes", "ipc_img_dropped", "ipc_img_ema_ms", "mask_offload_ema_ms",
            "frame_pool_allocs", "frame_pool_reuses", "parallel_2p_pct", "relay_1p_pct", "webcam_recoveries",
            "gpu_backend", "gpu_aux_jobs", "gpu_aux_hits", "gpu_aux_ema_ms", "gpu_preproc_ema_ms", "infer_ema_ms",
        })
        self.assertEqual(payload["total_frames"], 90)
        self.assertEqual(payload["preview_frames"], 0)
        self.assertEqual(payload["cv2_threads"], 3)
        self.assertEqual(payload["ipc_img_writes"], 11)
        self.assertEqual(payload["ipc_img_dropped"], 2)
        self.assertEqual(payload["ipc_img_ema_ms"], 0.5)
        self.assertEqual(payload["ipc_bgra_writes"], 0)
        self.assertEqual((payload["frame_pool_allocs"], payload["frame_pool_reuses"]), (0, 0))
        self.assertEqual((payload["parallel_2p_pct"], payload["relay_1p_pct"]), (0.0, 0.0))
        self.assertEqual(payload["gpu_backend"], "cpu")
        self.assertEqual(payload["infer_ema_ms"], 4.0)
        self.assertEqual(payload["gpu_preproc_ema_ms"], 0.0)
        self.assertEqual((payload["gpu_aux_jobs"], payload["gpu_aux_hits"], payload["gpu_aux_ema_ms"]), (0, 0, 0.0))
        self.assertEqual(payload["avg_fps"], round(90 / max(1.0, payload["duration_s"]), 1))
        labels = [c.kwargs.get("event_label") for c in h.logger.log_gpu_diagnostics.call_args_list]
        self.assertEqual(labels, ["Tracking Session GPU Init", "Tracking Session GPU Summary"])

    def test_preview_frames_counted(self):
        h = _Harness()
        h.packets = [_packet(1), _packet(2)]
        h.keys = [NO_KEY, NO_KEY, ESC]
        h.run()
        payload = h.logger.stop_telemetry_tracking.call_args.args[0]
        self.assertEqual(payload["preview_frames"], 2)

    def test_body_cache_summaries(self):
        h = _stopped_headless({"webcam_players": 2})
        for slot in h.tracker.slots[:3]:
            slot.body_cache.get_summary.return_value = {
                "bones_cm": {"arm": 30}, "learning_pct": 50, "composite_height_m": 1.7, "room_z_m": 2.5,
                "floor_y_norm": 0.9,
            }
        h.run()
        h.tracker.slots[0].body_cache.save_session_snapshot.assert_called_once_with(slot_index=0)
        h.tracker.slots[1].body_cache.save_session_snapshot.assert_not_called()
        h.tracker.slots[2].body_cache.get_summary.assert_not_called()  # beyond max_players
        tracking = [c.args[2] for c in h.logger.log_event.call_args_list if c.args[:2] == ("INFO", "TRACKING")]
        self.assertEqual(len(tracking), 2)
        self.assertTrue(tracking[0].startswith("SessionBodyCache P1 (learned=50%)"))
        self.assertTrue(tracking[1].startswith("SessionBodyCache P2"))

    def test_body_cache_error_skips_rest_of_summary_but_stops_telemetry_once(self):
        h = _stopped_headless()
        h.tracker.slots[0].body_cache.get_summary.side_effect = RuntimeError("cache")
        self.assertTrue(h.run())
        messages = [c.args[2] for c in h.logger.log_event.call_args_list if len(c.args) > 2]
        self.assertFalse(any(str(m).startswith("Multi-core session summary") for m in messages))
        labels = [c.kwargs.get("event_label") for c in h.logger.log_gpu_diagnostics.call_args_list]
        self.assertEqual(labels, ["Tracking Session GPU Init"])  # the summary was skipped
        h.logger.stop_telemetry_tracking.assert_called_once_with()  # without a summary
        self.assertEqual(h.closed, 1)

    def test_telemetry_stopped_once_with_the_summary(self):
        h = _stopped_headless()
        self.assertTrue(h.run())
        h.logger.stop_telemetry_tracking.assert_called_once()
        self.assertEqual(len(h.logger.stop_telemetry_tracking.call_args.args), 1)

    def test_telemetry_stop_error_with_the_summary_is_not_retried(self):
        h = _stopped_headless()
        h.logger.stop_telemetry_tracking.side_effect = RuntimeError("flush")
        self.assertTrue(h.run())
        h.logger.stop_telemetry_tracking.assert_called_once()
        self.assertEqual(h.closed, 1)

    def test_log_sequence(self):
        h = _stopped_headless()
        h.run()
        self.assertEqual(h.log_pairs(), [
            ("INFO", "PIPELINE"), ("INFO", "SCHEDULER"), ("INFO", "PIPELINE"), ("INFO", "PIPELINE"),
        ])
        msgs = [c.args[2] for c in h.logger.log_event.call_args_list]
        self.assertIn("cpu_cores=8, cv2_threads=3, webcam_backend=webcam, fourcc=native", msgs[0])
        self.assertEqual(msgs[1], "CPU anti-contention scheduler active: topo | relay_1p=OFF")
        self.assertEqual(msgs[2], "Tracking rate capped at 30 frames/s (camera captures at 30 FPS).")
        self.assertTrue(msgs[3].startswith("Multi-core session summary: pose_frames=0, preview_frames=0, "))
        summary = ("640x480@30FPS, mode=webcam, players=1P, preset=balanced, model=full, infer=auto, "
                   "seg=accurate, lock=True, cv2_threads=3/8c")
        h.logger.map_active_controller.assert_called_once_with(
            controller_type="camera", name="Standard Webcam", details=summary,
        )
        h.logger.start_telemetry_tracking.assert_called_once_with(
            source="camera", song_name="DanceSession", coach_id=0, config_summary=summary,
        )

    def test_log_relay_on_and_cap_off(self):
        h = _stopped_headless({"webcam_preset": "640x480 @ 60 FPS", "tracking_fps_cap": 0})
        h.run()
        msgs = [c.args[2] for c in h.logger.log_event.call_args_list]
        self.assertEqual(msgs[1], "CPU anti-contention scheduler active: topo | relay_1p=ON x2")
        self.assertEqual(msgs[2], "Tracking rate cap off: every camera frame is tracked.")

    def test_start_logging_error_is_swallowed(self):
        h = _stopped_headless()
        h.logger.map_active_controller.side_effect = RuntimeError("log")
        self.assertTrue(h.run())
        h.logger.start_telemetry_tracking.assert_not_called()
        self.assertEqual(h.closed, 1)

    def test_tuner_profile_logging(self):
        entry = {"calibrated_via_wizard": True, "baseline_z_m": 2.4, "span_x_m": 1.5}
        for usable, expected in ((True, "Applied Skalitz Tuner profile 'webcam:0'"), (False, "Skipped Skalitz Tuner")):
            with self.subTest(usable=usable):
                h = _stopped_headless({"room_calibration_cache": {"webcam:0": entry}})
                h.play_space_enabled = True
                with (
                    mock.patch("skalitz.kinematics.play_space_calibrator.is_room_calibration_usable", return_value=usable),
                    mock.patch(
                        "skalitz.kinematics.play_space_calibrator.compute_play_space_score",
                        return_value=SimpleNamespace(score=80, rating="Good"),
                    ),
                ):
                    h.run()
                self.assertEqual(h.log_pairs()[:2], [("INFO", "PIPELINE"), ("INFO", "TUNER")])
                self.assertIn(expected, h.logger.log_event.call_args_list[1].args[2])

    def test_tuner_profile_not_logged_when_disabled(self):
        h = _stopped_headless({"room_calibration_cache": {"webcam:0": {"calibrated_via_wizard": True}}})
        h.play_space_enabled = False
        h.run()
        self.assertNotIn(("INFO", "TUNER"), h.log_pairs())


class TestRoomCalibrationSave(unittest.TestCase):
    def _ready(self, cfg=None, frames=100, pitch_samples=20, floor_samples=20):
        h = _stopped_headless(cfg)
        h.total_frames = frames
        slot = h.tracker.slots[0]
        slot.calibrator.camera_pitch_deg = 7.5
        slot.calibrator._pitch_samples = [0.0] * pitch_samples
        slot.body_cache.floor_y_norm = 0.91
        slot.body_cache._floor_samples = floor_samples
        return h

    def test_saves_pitch_and_floor_and_syncs_config(self):
        h = self._ready()
        h.run()
        h.config_manager.update_room_calibration.assert_called_once_with("webcam:0", pitch_deg=7.5, floor_y_norm=0.91)
        self.assertEqual(h.cfg["room_calibration_cache"], {"saved": {"pitch_deg": 1.0}})
        self.assertIsNot(h.cfg["room_calibration_cache"], h.config_manager.config["room_calibration_cache"])
        self.assertTrue(h.subsequence([("timer", False), "bridge.write_empty"]))

    def test_partial_samples(self):
        h = self._ready(pitch_samples=19)
        h.run()
        h.config_manager.update_room_calibration.assert_called_once_with("webcam:0", pitch_deg=None, floor_y_norm=0.91)
        h = self._ready(floor_samples=19)
        h.run()
        h.config_manager.update_room_calibration.assert_called_once_with("webcam:0", pitch_deg=7.5, floor_y_norm=None)

    def test_nothing_converged_saves_nothing(self):
        h = self._ready(pitch_samples=5, floor_samples=5)
        h.run()
        h.m_cm_cls.assert_not_called()

    def test_not_saved_for_short_session_or_room_memory_off(self):
        for cfg, frames in (({}, 59), ({"room_memory_enabled": False}, 100)):
            with self.subTest(cfg=cfg, frames=frames):
                h = self._ready(cfg, frames=frames)
                h.run()
                h.m_cm_cls.assert_not_called()
                self.assertNotIn("room_calibration_cache", h.cfg)

    def test_wizard_profile_blocks_save_only_when_calibration_enabled(self):
        cache = {"webcam:0": {"calibrated_via_wizard": True}}
        for enabled, saved in ((True, False), (False, True)):
            with self.subTest(enabled=enabled):
                h = self._ready({"room_calibration_cache": dict(cache)})
                h.play_space_enabled = enabled
                h.run()
                self.assertEqual(h.config_manager.update_room_calibration.called, saved)

    def test_teardown_reads_live_config_for_wizard_profile(self):
        h = self._ready()
        h.play_space_enabled = True
        h.stop_event = _FakeEvent(h, set_after_waits=1)
        orig = _FakePoseWorker.set_preview_visibility

        def set_vis(self, fg, bg):
            orig(self, fg, bg)
            # the GUI adds a wizard profile mid-session: the session-start copy does not have it
            h.cfg["room_calibration_cache"] = {"webcam:0": {"calibrated_via_wizard": True}}

        with mock.patch.object(_FakePoseWorker, "set_preview_visibility", set_vis):
            h.run()
        h.m_cm_cls.assert_not_called()

    def test_save_error_is_swallowed(self):
        h = self._ready()
        h.config_manager.update_room_calibration.side_effect = RuntimeError("disk")
        self.assertTrue(h.run())
        self.assertEqual(h.closed, 1)


class TestPhoneReference(unittest.TestCase):
    def _server(self, slots):
        srv = mock.MagicMock()
        srv.running = True
        srv.get_status.return_value = {"slots": slots}
        return srv

    def test_attach_feed_and_detach(self):
        h = _Harness(headless=True)
        h.stop_event = _FakeEvent(h, set_after_waits=2)
        srv = self._server([{"connected": False, "reserved": False}, {"connected": True, "device_name": "Pixel"}])
        h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
        seen = []
        orig = _FakePoseWorker.set_preview_visibility

        def set_vis(self, fg, bg):
            orig(self, fg, bg)
            seen.append(ts.get_energy_calibration_status())

        with mock.patch.object(_FakePoseWorker, "set_preview_visibility", set_vis):
            self.assertTrue(h.run())
        h.logger.start_phone_telemetry_tracking.assert_called_once_with(device_name="Pixel")
        self.assertEqual(seen[0], {"active": True, "device_name": "Pixel", "windows": 0, "ready": False})
        self.assertEqual(h.pose_worker.body_observer_at_start, h.calibrator.feed_body)
        self.assertIsNone(h.pose_worker.body_observer)
        calls = srv.set_imu_observer.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[1].args[0])
        self.assertEqual(ts.get_energy_calibration_status()["active"], False)
        self.assertEqual(h.calibrator.update.call_count, 2)
        self.assertEqual(h.calibrator.update.call_args.args[1], 1.0)

        observer = calls[0].args[0]
        observer(1, "Pixel", (0.1, 0.2, 0.3), (1.0, 2.0, 3.0), 100, {"square": True, "cross": True, "circle": False})
        rec = h.logger.record_phone_telemetry_sample.call_args.kwargs
        self.assertEqual(rec["buttons"], "cross+square")
        self.assertEqual((rec["slot_idx"], rec["device_name"]), (1, "Pixel"))
        self.assertEqual((rec["ax"], rec["ay"], rec["az"], rec["gx"], rec["gy"], rec["gz"], rec["hz"]),
                         (0.1, 0.2, 0.3, 1.0, 2.0, 3.0, 100.0))
        self.assertEqual(h.calibrator.feed_phone.call_args.args[1], (0.1, 0.2, 0.3))
        observer(0, "Pixel", (0, 0, 0), (0, 0, 0), 50, None)
        self.assertEqual(h.logger.record_phone_telemetry_sample.call_args.kwargs["buttons"], "")

    def test_reserved_slot_uses_default_name(self):
        h = _stopped_headless()
        srv = self._server([{"connected": False, "reserved": True}])
        h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
        h.run()
        h.logger.start_phone_telemetry_tracking.assert_called_once_with(device_name="Smartphone")

    def test_no_active_slot_or_stopped_server(self):
        for running, slots in ((True, [{"connected": False}]), (False, [{"connected": True}]), (True, None)):
            with self.subTest(running=running, slots=slots):
                h = _stopped_headless()
                srv = self._server(slots)
                srv.running = running
                h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
                h.run()
                srv.set_imu_observer.assert_not_called()
                self.assertIsNone(h.pose_worker.body_observer_at_start)

    def test_stale_status_cleared_without_phone(self):
        ts._ENERGY_CALIBRATION_STATUS.update(stale=True)
        h = _stopped_headless()
        h.run()
        self.assertEqual(ts.get_energy_calibration_status(), {"active": False})

    def test_attach_failure_keeps_calibrator_on_body_observer(self):
        h = _stopped_headless()
        srv = self._server([{"connected": True, "device_name": "Pixel"}])
        srv.set_imu_observer.side_effect = RuntimeError("observer")
        h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
        self.assertTrue(h.run())
        self.assertEqual(srv.set_imu_observer.call_count, 1)  # no detach: the server was never kept
        self.assertEqual(h.pose_worker.body_observer_at_start, h.calibrator.feed_body)

    def test_energy_calibration_published_each_iteration(self):
        h = _Harness(headless=True)
        h.stop_event = _FakeEvent(h, set_after_waits=1)
        srv = self._server([{"connected": True, "device_name": "Pixel"}])
        h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
        h.calibrator.update.return_value = {"ready": False, "windows": 3}
        h.cfg["energy_scale"] = 0.8
        seen = []
        orig = _FakePoseWorker.set_preview_visibility

        def set_vis(self, fg, bg):
            orig(self, fg, bg)
            seen.append(ts.get_energy_calibration_status())

        with mock.patch.object(_FakePoseWorker, "set_preview_visibility", set_vis):
            h.run()
        self.assertEqual(seen[0]["windows"], 3)
        self.assertEqual(seen[0]["energy_scale"], 0.8)
        self.assertEqual(h.tracker.slots[0].cfg["energy_scale"], 0.8)


_RELEASES = (
    ("cv2_threads", 7), "scheduler.restore", ("qos", False, False), ("timer", False), "emulator.stop",
    "bridge.write_empty", "camera.release", "tracker.close", "destroyWindow", "on_close",
)


class TestSetupFailureCleanup(unittest.TestCase):
    """A setup failure after resources were acquired releases each of them exactly once, then re-raises."""

    def _released(self, h):
        return [e for e in h.events if e in _RELEASES or (isinstance(e, tuple) and e[0] in ("pose.stop", "image.stop", "gpu.stop"))]

    def _assert_once(self, h, names):
        for name in names:
            self.assertEqual(h.events.count(name), 1, f"{name} released {h.events.count(name)}x: {h.events}")
        for name in set(_RELEASES) - set(names):
            self.assertNotIn(name, h.events, f"{name} released but never acquired: {h.events}")

    def test_ps4_bring_up_failure_restores_process_tuning(self):
        h = _Harness({"camera_mode": "pscam"})
        h.camera_manager.initialize_ps4_camera.side_effect = RuntimeError("firmware")
        with self.assertRaisesRegex(RuntimeError, "firmware"):
            h.run()
        self._assert_once(h, [("cv2_threads", 7), ("qos", False, False), ("timer", False), "on_close"])

    def test_bridge_failure_restores_process_tuning(self):
        h = _Harness()
        h.fail["bridge"] = RuntimeError("mmap")
        with self.assertRaisesRegex(RuntimeError, "mmap"):
            h.run()
        self._assert_once(h, [("cv2_threads", 7), ("qos", False, False), ("timer", False), "on_close"])

    def test_emulator_start_failure_stops_it_and_blanks_bridge(self):
        h = _Harness({"emulate_kinect_enabled": True})

        def boom():
            h.events.append("emulator.start")
            raise RuntimeError("inject")

        h.emulator.start.side_effect = boom
        with self.assertRaisesRegex(RuntimeError, "inject"):
            h.run()
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "emulator.stop", "bridge.write_empty", "on_close",
        ])

    def test_overlay_failure_releases_camera_tracker_bridge(self):
        h = _Harness({"emulate_kinect_enabled": True})
        h.fail["overlay"] = RuntimeError("overlay")
        with self.assertRaisesRegex(RuntimeError, "overlay"):
            h.run()
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "emulator.stop", "bridge.write_empty",
            "camera.release", "tracker.close", "on_close",
        ])
        # same release order as the normal teardown
        self.assertTrue(h.subsequence([
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "emulator.stop", "bridge.write_empty",
            "camera.release", "tracker.close", "on_close",
        ]))

    def test_window_failure_destroys_the_window(self):
        h = _Harness()
        h.fail["namedWindow"] = RuntimeError("gui")
        with self.assertRaisesRegex(RuntimeError, "gui"):
            h.run()
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "bridge.write_empty", "camera.release",
            "tracker.close", "destroyWindow", "on_close",
        ])

    def test_headless_setup_failure_leaves_windows_alone(self):
        h = _Harness(headless=True)
        h.fail["scheduler"] = RuntimeError("sched")
        with self.assertRaisesRegex(RuntimeError, "sched"):
            h.run()
        h.m_destroy.assert_not_called()
        self.assertNotIn("scheduler.restore", h.events)
        self.assertEqual(h.closed, 1)

    def test_scheduler_pin_failure_restores_the_thread(self):
        h = _Harness(headless=True)
        h.scheduler.configure_current_thread.side_effect = RuntimeError("pin")
        with self.assertRaisesRegex(RuntimeError, "pin"):
            h.run()
        self._assert_once(h, [
            ("cv2_threads", 7), "scheduler.restore", ("qos", False, False), ("timer", False), "bridge.write_empty",
            "camera.release", "tracker.close", "on_close",
        ])

    def test_worker_start_failures_stop_started_workers(self):
        for point in ("image.start", "pose.start"):
            with self.subTest(point=point):
                h = _Harness(headless=True)
                h.gpu.is_opencl_aux_active = True
                h.fail[point] = RuntimeError(point)
                with self.assertRaisesRegex(RuntimeError, point):
                    h.run()
                stops = [e for e in h.events if isinstance(e, tuple) and e[0].endswith(".stop")]
                expected = [("image.stop", 1.5), ("gpu.stop", 1.5)]
                if point == "pose.start":
                    expected = [("pose.stop", 2.0)] + expected
                self.assertEqual(stops, expected)
                self._assert_once(h, [
                    ("cv2_threads", 7), "scheduler.restore", ("qos", False, False), ("timer", False),
                    "bridge.write_empty", "camera.release", "tracker.close", "on_close",
                ])
                h.logger.stop_telemetry_tracking.assert_called_once_with()

    def test_late_failure_detaches_phone_observer(self):
        h = _Harness(headless=True)
        srv = mock.MagicMock()
        srv.running = True
        srv.get_status.return_value = {"slots": [{"connected": True, "device_name": "Pixel"}]}
        h.phone_module._GLOBAL_PHONE_CTRL_SERVER = srv
        h.fail["pose.start"] = RuntimeError("pose")
        with self.assertRaises(RuntimeError):
            h.run()
        self.assertEqual(srv.set_imu_observer.call_count, 2)
        self.assertIsNone(srv.set_imu_observer.call_args.args[0])
        self.assertIsNone(h.pose_worker.body_observer)
        self.assertFalse(ts.get_energy_calibration_status()["active"])

    def test_tracker_post_init_failure_closes_tracker(self):
        h = _Harness({"camera_mode": "pscam"})

        class _StereoFails(_FakeTracker):
            @property
            def stereo_mode(self):
                return "disabled"

            @stereo_mode.setter
            def stereo_mode(self, value):
                if value != "disabled":
                    raise RuntimeError("stereo")

        h.tracker = _StereoFails(h.events)
        self.assertFalse(h.run())
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "bridge.write_empty", "camera.release",
            "tracker.close", "on_close",
        ])

    def test_early_cleanup_survives_bridge_error(self):
        h = _Harness()
        h.tracker_error = RuntimeError("no model")

        def boom():
            h.events.append("bridge.write_empty")
            raise RuntimeError("bridge")

        h.bridge.write_empty.side_effect = boom
        self.assertFalse(h.run())
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "bridge.write_empty", "camera.release", "on_close",
        ])

    def test_close_callback_error_does_not_repeat_cleanup(self):
        h = _Harness()
        h.tracker_error = RuntimeError("no model")

        def on_close_boom():
            h.closed += 1
            h.events.append("on_close")
            raise RuntimeError("callback")

        h._on_close = on_close_boom
        with self.assertRaisesRegex(RuntimeError, "callback"):
            h.run()
        self._assert_once(h, [
            ("cv2_threads", 7), ("qos", False, False), ("timer", False), "bridge.write_empty", "camera.release", "on_close",
        ])


class TestTeardownGuards(unittest.TestCase):
    """A failing release step in the normal teardown never skips the steps after it."""

    def _ended_cleanly(self, h):
        self.assertTrue(h.run())
        for name in ("bridge.write_empty", "camera.release", "tracker.close", "destroyWindow", "on_close"):
            self.assertEqual(h.events.count(name), 1, f"{name}: {h.events}")
        self.assertIn("[INFO] Tracking session ended.", h.stdout)

    def test_camera_release_error(self):
        h = _Harness()
        h.camera.release_raises = True
        self._ended_cleanly(h)
        self.assertIn("camera", h.stdout.split("[WARN]", 1)[1])

    def test_bridge_error(self):
        h = _Harness()

        def boom():
            h.events.append("bridge.write_empty")
            raise RuntimeError("bridge")

        h.bridge.write_empty.side_effect = boom
        self._ended_cleanly(h)

    def test_tracker_close_error(self):
        h = _Harness()
        h.tracker.close_raises = True
        self._ended_cleanly(h)

    def test_emulator_stop_error(self):
        h = _Harness({"emulate_kinect_enabled": True})

        def boom():
            h.events.append("emulator.stop")
            raise RuntimeError("emu")

        h.emulator.stop.side_effect = boom
        self._ended_cleanly(h)
        self.assertEqual(h.events.count("emulator.stop"), 1)

    def test_wizard_profile_check_error_skips_the_save(self):
        h = _Harness()
        h.total_frames = 100
        slot = h.tracker.slots[0]
        slot.calibrator.camera_pitch_deg = 7.5
        slot.calibrator._pitch_samples = [0.0] * 20
        h.play_space_error = RuntimeError("flag")
        self._ended_cleanly(h)
        h.m_cm_cls.assert_not_called()

class TestPureHelpers(unittest.TestCase):
    def test_compute_ipc_caps(self):
        self.assertEqual(ts._compute_ipc_caps({}, False), (30.0, 0.0, 30.0))
        self.assertEqual(ts._compute_ipc_caps({}, True), (30.0, 12.0, 30.0))
        self.assertEqual(ts._compute_ipc_caps({"low_end_mode": True, "ipc_silhouette_hz": 10}, True), (30.0, 0.0, 10.0))
        self.assertEqual(ts._compute_ipc_caps({"tracking_fps_cap": 500, "ipc_silhouette_hz": 99}, False), (120.0, 30.0, 60.0))
        self.assertEqual(ts._compute_ipc_caps({"tracking_fps_cap": 0, "ipc_silhouette_hz": 0}, False), (0.0, 30.0, 0.0))

    def test_should_enable_1p_relay(self):
        self.assertTrue(ts._should_enable_1p_relay({}, False, 60, 6))
        self.assertTrue(ts._should_enable_1p_relay({}, False, 50, 16))
        self.assertFalse(ts._should_enable_1p_relay({}, True, 60, 16))
        self.assertFalse(ts._should_enable_1p_relay({}, False, 49, 16))
        self.assertFalse(ts._should_enable_1p_relay({}, False, 60, 5))
        self.assertFalse(ts._should_enable_1p_relay({"relay_1p_enabled": False}, False, 60, 16))

    def test_preset_for_mode(self):
        self.assertEqual(ts._preset_for_mode({}, "pscam"), "1280x800 @ 60 FPS")
        self.assertEqual(ts._preset_for_mode({}, "phone_cam"), "640x480 @ 30 FPS")
        self.assertEqual(ts._preset_for_mode({}, "webcam"), "640x480 @ 30 FPS")
        self.assertEqual(ts._preset_for_mode({"webcam_preset": "x"}, "other"), "x")
        self.assertEqual(ts._preset_for_mode({"pscam_preset": "p", "webcam_preset": "w"}, "pscam"), "p")

    def test_resolve_camera_index(self):
        with mock.patch.object(ts, "CameraManager") as cm:
            cm.enumerate_cameras.return_value = [SimpleNamespace(index=1, is_pscam=False), SimpleNamespace(index=4, is_pscam=True)]
            self.assertEqual(ts._resolve_camera_index("pscam", -1), 4)
            self.assertEqual(ts._resolve_camera_index("webcam", -1), 1)
            self.assertEqual(ts._resolve_camera_index("webcam", 3), 3)
            self.assertEqual(ts._resolve_camera_index("phone_cam", -1), -1)
            self.assertEqual(cm.enumerate_cameras.call_count, 2)
            cm.enumerate_cameras.return_value = []
            self.assertEqual(ts._resolve_camera_index("pscam", -1), 0)

    def test_room_calibration_values_tolerates_missing_attributes(self):
        self.assertEqual(ts._room_calibration_values(SimpleNamespace()), (None, None))
        self.assertEqual(ts._room_calibration_values(SimpleNamespace(slots=[])), (None, None))
        self.assertEqual(ts._room_calibration_values(SimpleNamespace(slots=[SimpleNamespace()])), (None, None))
        slot = SimpleNamespace(
            calibrator=SimpleNamespace(camera_pitch_deg=3, _pitch_samples=[0] * 20),
            body_cache=SimpleNamespace(floor_y_norm=0.8),  # no _floor_samples: 0
        )
        self.assertEqual(ts._room_calibration_values(SimpleNamespace(slots=[slot])), (3.0, None))

    def test_has_wizard_room_profile(self):
        cfg = {"room_calibration_cache": {"k": {"calibrated_via_wizard": True}}}
        target = "skalitz.kinematics.play_space_calibrator.play_space_calibration_enabled"
        with mock.patch(target, return_value=True):
            self.assertTrue(ts._has_wizard_room_profile(cfg, "k"))
            self.assertFalse(ts._has_wizard_room_profile(cfg, "other"))
            self.assertFalse(ts._has_wizard_room_profile({"room_calibration_cache": []}, "k"))
            self.assertFalse(ts._has_wizard_room_profile({}, "k"))
        with mock.patch(target, return_value=False):
            self.assertFalse(ts._has_wizard_room_profile(cfg, "k"))

    def test_build_telemetry_summary_rounding(self):
        image = SimpleNamespace(writes_completed=5, dropped_stale=1, write_ms_ema=1.23456, bgra_writes=3, mask_build_ms_ema=2.555)
        aux = SimpleNamespace(jobs_completed=2, cache_hits=1, gpu_ms_ema=0.987)
        out = ts._build_telemetry_summary(
            10.0, 300, 120, 4, image, SimpleNamespace(_stall_recovery_count=2), {"preproc_ms_ema": 0.4}, aux,
            {"relay_1p_pct": 55.0}, (7, 9),
        )
        self.assertEqual(out["avg_fps"], 30.0)
        self.assertEqual(out["ipc_img_ema_ms"], 1.23)
        self.assertEqual(out["mask_offload_ema_ms"], round(2.555, 2))
        self.assertEqual((out["frame_pool_allocs"], out["frame_pool_reuses"]), (7, 9))
        self.assertEqual(out["gpu_backend"], "cpu_disabled")
        self.assertEqual(out["gpu_aux_ema_ms"], 0.99)
        self.assertEqual(out["relay_1p_pct"], 55.0)
        self.assertEqual(out["webcam_recoveries"], 2)
        self.assertEqual(out["ipc_mask_only_writes"], 0)


if __name__ == "__main__":
    unittest.main()
