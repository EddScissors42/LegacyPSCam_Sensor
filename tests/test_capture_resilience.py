"""
Regression tests for capture/pipeline resilience:
PTS clock refinement, webcam exposure restore, shutter options on pre-warmed cameras,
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
            cam = _open_fake_camera()
            if recover:
                cam._recover_webcam_stream(reason="test")
            self.assertEqual(_FakeCap.device[cv2.CAP_PROP_EXPOSURE], -7.0)
            cam.release()
        return _FakeCap.device

    def test_original_exposure_is_restored_even_after_stall_recovery(self):
        for auto in (0.75, 0.25):
            for recover in (False, True):
                with self.subTest(auto=auto, recover=recover):
                    dev = self._run(auto, recover)
                    self.assertEqual(dev[cv2.CAP_PROP_AUTO_EXPOSURE], auto)
                    self.assertEqual(dev[cv2.CAP_PROP_EXPOSURE], -4.0)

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

    def test_warmup_honours_shutter_options(self):
        from ui.controllers import camera_controller as mod

        ctl = mod.CameraController.__new__(mod.CameraController)
        ctl.cfg = {"camera_mode": "webcam", "anti_motion_blur_enabled": False, "shutter_exposure_ev": -5}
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
        self.assertIs(cam_cls.call_args.kwargs["anti_motion_blur"], False)
        self.assertEqual(cam_cls.call_args.kwargs["shutter_exposure_ev"], -5)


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
            tracked=True, kinect_joints=[(0.0, 0.0, 2.0, 1.0)] * 20, body25=None, pixel_joints=None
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
