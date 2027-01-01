"""
Closing a webcam session while the capture thread is stuck (a read() or a stall recovery inside
cv2.VideoCapture() that takes longer than release()'s 1.5 s wait) must still free the webcam, and a
recovery that started before the release must not reopen it (sensor/camera_capture.py).
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

import sensor.camera_capture as cc


def setUpModule():
    # The fakes replace cv2.VideoCapture only: without this the real camera lists of the PC would be read
    patcher = mock.patch("sensor.camera_capture.get_windows_camera_devices_win32", lambda: [])
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class _Cap:
    """Fake VideoCapture: counts open handles; read() fails so the loop goes into stall recovery."""

    live = 0
    slow_open = threading.Event()     # when set, the next open blocks until `release_open`
    release_open = threading.Event()
    entered_slow_open = threading.Event()

    def __init__(self, *_a):
        if _Cap.slow_open.is_set():
            _Cap.slow_open.clear()
            _Cap.entered_slow_open.set()
            _Cap.release_open.wait(10)
        _Cap.live += 1
        self._open = True

    def isOpened(self):
        return self._open

    def read(self):
        time.sleep(0.002)
        return False, None

    def set(self, *_a):
        return True

    def get(self, prop):
        return 30.0 if prop == cc.cv2.CAP_PROP_FPS else 0.0

    def release(self):
        if self._open:
            self._open = False
            _Cap.live -= 1


class TestWebcamRelease(unittest.TestCase):
    def setUp(self):
        _Cap.live = 0
        for ev in (_Cap.slow_open, _Cap.release_open, _Cap.entered_slow_open):
            ev.clear()

    def test_webcam_freed_when_release_happens_during_a_slow_recovery(self):
        with mock.patch.object(cc.cv2, "VideoCapture", _Cap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ):
            cam = cc.LatestFrameCamera(0, target_fps=30)
            self.assertEqual(_Cap.live, 1)
            # Make the stall recovery start soon, and its reopen hang
            cam._last_recovery_ts = 0.0
            cam._last_good_frame_ts = time.perf_counter() - 10.0
            cam.frame_seq = 1
            _Cap.slow_open.set()
            self.assertTrue(_Cap.entered_slow_open.wait(5), "stall recovery never started")
            th = cam.thread
            cam.release()                    # gives up after 1.5 s: the thread is inside VideoCapture()
            _Cap.release_open.set()          # the slow open finishes after the release
            th.join(3)
        self.assertFalse(th.is_alive())
        self.assertEqual(_Cap.live, 0, "webcam left open after release()")
        self.assertIsNone(cam.cap)

    def test_recovery_never_reopens_after_release_started(self):
        with mock.patch.object(cc.cv2, "VideoCapture", _Cap), mock.patch.object(
            cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda *_a: None)
        ), mock.patch.object(cc.LatestFrameCamera, "_start_capture_thread", lambda self: None):
            cam = cc.LatestFrameCamera(0, target_fps=30)
            cam._stop_event.set()
            self.assertFalse(cam._recover_webcam_stream(reason="test"))
        self.assertEqual(_Cap.live, 0)


if __name__ == "__main__":
    unittest.main()
