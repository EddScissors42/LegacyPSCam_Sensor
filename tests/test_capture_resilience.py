"""
Regression tests for capture/pipeline resilience:
PTS clock refinement, webcam exposure (explicit mode, shutter tuning, hand back in auto), shutter options on pre-warmed cameras,
relay wake-up and camera-stall reporting to the game.
"""
from __future__ import annotations

from concurrent.futures import Future
import random
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from sensor import camera_capture as cc
from skalitz.engine.async_pipeline import AsyncPoseWorker

from tests._platform import windows_only


def setUpModule():
    # The fakes replace cv2.VideoCapture only: without this the real camera lists of the PC would be read
    patcher = mock.patch("sensor.camera_capture.get_windows_camera_devices_win32", lambda: [])
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class _FakeCap:
    """Webcam whose exposure state outlives the handle, like a real UVC driver."""

    device: dict = {}

    def __init__(self, *_args):
        self.props = {}

    def isOpened(self):
        return True

    def set(self, key, value):
        (self.device if key in self.device else self.props)[key] = value
        return True

    def get(self, key):
        return self.device.get(key, self.props.get(key, 0.0))

    def release(self):
        pass


def _open_fake_camera(**kwargs) -> cc.LatestFrameCamera:
    with mock.patch.object(cc.LatestFrameCamera, "_start_capture_thread", lambda self: None):
        return cc.LatestFrameCamera(0, **kwargs)


class TestPtsCadenceClock(unittest.TestCase):
    def test_rate_converges_and_stays_monotonic_under_usb_jitter(self):
        for seed in range(12):
            rng = random.Random(seed)
            cam = cc.LatestFrameCamera.__new__(cc.LatestFrameCamera)
            cam._pts_prev_raw = cam._pts_ticks_per_sec = cam._pts_locked_ts = None
            cam._pts_cal_samples = []
            out = []
            for i in range(60 * 20):
                t = i / 60.0
                host = 100.0 + t + min(0.015, rng.expovariate(1.0 / 0.004))
                # Start near the 32-bit limit so the counter wraps mid-run
                out.append(cam._apply_hw_pts_cadence_lock(int(4.2e9 + t * 48e6) & 0xFFFFFFFF, host))
            self.assertAlmostEqual(cam._pts_ticks_per_sec / 48e6, 1.0, delta=0.003)
            self.assertTrue(np.all(np.diff(out) > 0.0))
            settled = np.diff(out[120:])
            self.assertLess(float(np.sqrt(np.mean((settled - 1 / 60.0) ** 2))), 0.001)


class TestWebcamExposure(unittest.TestCase):
    def _run(self, auto: float, recover: bool) -> dict:
        _FakeCap.device = {cv2.CAP_PROP_AUTO_EXPOSURE: auto, cv2.CAP_PROP_EXPOSURE: -4.0}
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ):
            # Shutter locked (the capture class still supports it, off by default)
            cam = _open_fake_camera(anti_motion_blur=True)
            if recover:
                cam._recover_webcam_stream(reason="test")
            self.assertEqual(_FakeCap.device[cv2.CAP_PROP_EXPOSURE], -7.0)
            cam.release()
        return _FakeCap.device

    def test_webcam_is_handed_back_in_auto_exposure_even_after_stall_recovery(self):
        # The previous mode cannot be read reliably (Media Foundation reports fixed values), so the
        # webcam always goes back to the driver default instead of a possibly dark manual exposure.
        for auto in (0.75, 0.25):
            for recover in (False, True):
                with self.subTest(auto=auto, recover=recover):
                    dev = self._run(auto, recover)
                    self.assertGreaterEqual(dev[cv2.CAP_PROP_AUTO_EXPOSURE], 0.75)

    def test_auto_exposure_is_requested_by_default(self):
        # Anti-Motion-Blur is off by default. Left alone, some drivers keep an auto mode that drops to 1-6 FPS
        _FakeCap.device = {cv2.CAP_PROP_AUTO_EXPOSURE: 0.0, cv2.CAP_PROP_EXPOSURE: -6.0}
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ):
            cam = _open_fake_camera()
            self.assertFalse(cam.anti_motion_blur)
            self.assertGreaterEqual(_FakeCap.device[cv2.CAP_PROP_AUTO_EXPOSURE], 0.75)
            self.assertFalse(cam._exp_tuning)
            cam.release()

    @windows_only("MSMF / DirectShow exposure conventions")
    def test_auto_exposure_uses_backend_specific_value_on_open_and_dshow_fallback(self):
        # MSMF requires 1.0 and DSHOW requires 0.75; passing MSMF's 1.0 to DSHOW stalls UVC drivers at ~1 FPS.
        calls = []

        class _BackendAwareCap(_FakeCap):
            def __init__(self, idx, api=None):
                super().__init__(idx, api)
                self._api = api

            def set(self, key, value):
                if key == cv2.CAP_PROP_AUTO_EXPOSURE:
                    calls.append((self._api, float(value)))
                return super().set(key, value)

        _FakeCap.device = {cv2.CAP_PROP_AUTO_EXPOSURE: 0.0, cv2.CAP_PROP_EXPOSURE: -6.0}
        with mock.patch.object(cc.cv2, "VideoCapture", _BackendAwareCap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ):
            cam = _open_fake_camera(anti_motion_blur=False)
            self.assertEqual(calls[-1], (cv2.CAP_MSMF, 1.0))
            cam._recover_webcam_stream(prefer_dshow=True, reason="msmf_no_first_frame")
            self.assertEqual(calls[-1], (cv2.CAP_DSHOW, 0.75))
            cam.release()

    def test_activate_live_resets_open_ts_when_prewarm_had_no_frame_yet(self):
        _FakeCap.device = {}
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ):
            cam = _open_fake_camera(is_prewarming=True, anti_motion_blur=False)
            cam._open_ts = time.perf_counter() - 5.0
            cam._last_good_frame_ts = cam._open_ts
            cam._consecutive_read_failures = 7
            cam.activate_live()
            self.assertFalse(cam.is_prewarming)
            self.assertLess(time.perf_counter() - cam._open_ts, 0.5)
            self.assertEqual(cam._consecutive_read_failures, 0)
            cam.release()

    def _tune(self, luma_at, fps_at, frames=400):
        """Feeds frames whose brightness and rate depend on the shutter, as a real sensor would."""
        _FakeCap.device = {cv2.CAP_PROP_AUTO_EXPOSURE: 0.75, cv2.CAP_PROP_EXPOSURE: -4.0}
        logs = []
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda _lvl, msg: logs.append(msg) if msg.startswith("Anti-Motion-Blur") else None)
        ):
            cam = _open_fake_camera(anti_motion_blur=True, shutter_exposure_ev=-7)
            t = 0.0
            for _ in range(frames):
                if not cam._exp_tuning:
                    break
                dev = _FakeCap.device
                manual = dev[cv2.CAP_PROP_AUTO_EXPOSURE] < 0.5
                ev = int(dev[cv2.CAP_PROP_EXPOSURE]) if manual else None
                t += 1.0 / fps_at(ev)
                cam._tune_exposure(np.full((480, 640, 3), luma_at(ev), np.uint8), t)
            state = (cam._exp_tuning, cam._exposure_locked, cam._exp_ev, dict(_FakeCap.device), logs)
            cam.release()
        return state

    def test_bright_room_keeps_the_fast_shutter(self):
        tuning, locked, ev, _, logs = self._tune(lambda ev: 120, lambda ev: 30.0)
        self.assertFalse(tuning)
        self.assertTrue(locked)
        self.assertEqual(ev, -7)
        self.assertEqual(logs, [])

    def test_dark_image_opens_the_shutter_until_it_is_usable(self):
        # Like the webcam measured on 2026-12-20: -7 is nearly black, every step doubles the light
        tuning, locked, ev, dev, logs = self._tune(
            lambda ev: 200 if ev is None else min(255, 2 * 2 ** (ev + 7)), lambda ev: 30.0
        )
        self.assertFalse(tuning)
        self.assertTrue(locked)
        self.assertEqual(ev, -2)
        self.assertEqual(dev[cv2.CAP_PROP_EXPOSURE], -2.0)
        self.assertIn("using -2", logs[0])

    def test_shutter_never_costs_frame_rate(self):
        tuning, locked, ev, _, logs = self._tune(
            lambda ev: 200 if ev is None else min(255, 2 * 2 ** (ev + 7)),
            lambda ev: 22.0 if ev is not None and ev >= -2 else 30.0,
        )
        self.assertFalse(tuning)
        self.assertEqual(ev, -3)
        self.assertIn("frame rate", logs[0])

    def test_too_dark_even_at_the_longest_shutter_falls_back_to_auto(self):
        tuning, locked, _, dev, logs = self._tune(lambda ev: 150 if ev is None else 3, lambda ev: 30.0)
        self.assertFalse(tuning)
        self.assertFalse(locked)
        self.assertGreaterEqual(dev[cv2.CAP_PROP_AUTO_EXPOSURE], 0.75)
        self.assertIn("auto exposure", logs[0])

    def test_prewarmed_camera_with_other_shutter_options_is_not_adopted(self):
        _FakeCap.device = {}
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap):
            cam = _open_fake_camera(anti_motion_blur=True, shutter_exposure_ev=-7)
        cam.running = True
        base = dict(camera_index=0, target_w=640, target_h=480, target_fps=30)
        self.assertTrue(cam.is_compatible(**base))
        self.assertTrue(cam.is_compatible(**base, anti_motion_blur=True, shutter_exposure_ev=-7))
        self.assertFalse(cam.is_compatible(**base, anti_motion_blur=False, shutter_exposure_ev=-7))
        self.assertFalse(cam.is_compatible(**base, anti_motion_blur=True, shutter_exposure_ev=-5))

    def test_warmup_never_locks_the_shutter(self):
        from ui.controllers import camera_controller as mod

        ctl = mod.CameraController.__new__(mod.CameraController)
        # Even an old in-memory config with the removed setting on leaves the webcam on auto-exposure
        ctl.cfg = {"camera_mode": "webcam", "anti_motion_blur_enabled": True, "shutter_exposure_ev": -5}
        ctl.camera_list = []
        ctl._is_closing = ctl._is_tracking_active = False
        ctl._warmup_lock = threading.RLock()
        ctl._warmup_thread = ctl._closer_thread = ctl._prewarmed_camera = None
        with mock.patch.object(mod, "LatestFrameCamera") as cam_cls:
            ctl.start_warmup_async()
            thread = ctl._warmup_thread
            if thread is not None:
                thread.join(timeout=5.0)
            cam_cls.assert_called_once()
        self.assertIs(cam_cls.call_args.kwargs.get("anti_motion_blur", False), False)
        self.assertNotIn("shutter_exposure_ev", cam_cls.call_args.kwargs)


class TestCameraWake(unittest.TestCase):
    def test_wake_waiters_ends_wait_without_reporting_a_frame(self):
        _FakeCap.device = {}
        with mock.patch.object(cc.cv2, "VideoCapture", _FakeCap):
            cam = _open_fake_camera()
        cam.running = True
        # Wake that arrives BEFORE the wait must not be lost
        cam.wake_waiters()
        t0 = time.perf_counter()
        self.assertFalse(cam.wait_for_new_frame(timeout=5.0))
        # Wake that arrives DURING the wait
        threading.Timer(0.02, cam.wake_waiters).start()
        self.assertFalse(cam.wait_for_new_frame(timeout=5.0))
        self.assertLess(time.perf_counter() - t0, 2.5)


class _Camera:
    """Delivers `frames` frames, then goes silent like an unplugged camera."""

    last_read_capture_ts = None

    def __init__(self, frames: int):
        self.frames = frames
        self.wakes = 0

    def read_synced(self, only_new=True):
        if self.frames <= 0:
            return False, None, None, 60.0
        self.frames -= 1
        return True, np.zeros((240, 320, 3), np.uint8), None, 60.0

    def wait_for_new_frame(self, timeout=0.01):
        time.sleep(0.002)
        return False

    def wake_waiters(self):
        self.wakes += 1


class TestPoseWorkerStall(unittest.TestCase):
    def _run(self, relay: bool):
        player = SimpleNamespace(
            tracked=True, kinect_joints=[(0.0, 0.0, 2.0, 1.0)] * 25, body25=None, pixel_joints=None
        )
        result = SimpleNamespace(
            any_tracked=True, primary_player=player, player_index_mask=None, players=[player], tracked_mask=1
        )

        def _job(*_a, **_k):
            fut = Future()
            fut.set_result(None)
            return SimpleNamespace(future=fut)

        tracker = SimpleNamespace(
            process_frame_multi=lambda *a, **k: result,
            prepare_relay_job=_job,
            finalize_relay_job=lambda *a, **k: result,
            calibrator=None,
        )
        masks, images = [], []
        bridge = SimpleNamespace(write_pose_only=lambda *a, **k: masks.append(k["tracked_mask"]))
        image_worker = SimpleNamespace(
            submit=lambda *a, **k: images.append((k["tracked"], k["skip_bgra"])),
            retain_latest_display_mask=lambda: None,
        )
        camera = _Camera(3)
        worker = AsyncPoseWorker(
            camera=camera,
            tracker=tracker,
            bridge=bridge,
            image_worker=image_worker,
            gesture_detector=mock.MagicMock(),
            session_logger=mock.MagicMock(),
            gpu_accel=mock.MagicMock(),
            enable_1p_relay=relay,
        )
        worker.CAMERA_STALL_S = 0.05
        worker.start()
        try:
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline and 0 not in masks:
                time.sleep(0.005)
            time.sleep(0.15)  # Several stall periods: must be reported once, not repeatedly
        finally:
            worker.stop()
        self.assertIsNone(worker.last_error)
        self.assertEqual(masks, [1, 1, 1, 0])
        self.assertEqual(images[-1], (False, True))
        return camera

    def test_dead_camera_releases_the_player_once(self):
        self._run(relay=False)

    def test_dead_camera_releases_the_player_in_relay_mode(self):
        self.assertEqual(self._run(relay=True).wakes, 3)


if __name__ == "__main__":
    unittest.main()
