"""
Camera discovery runs once at startup and only again when a device is plugged or unplugged:
the periodic PnP check compares against the state the last discovery saw, and the end of a
tracking session no longer forces a full rediscovery.
"""
from __future__ import annotations

import os
import threading
import time
import unittest
from unittest import mock


class TestCameraDiscoveryDedupe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def _controller(self, snapshot):
        from ui.controllers.camera_controller import CameraController
        from sensor.camera_manager import CameraInfo

        cc = CameraController()
        self.calls = 0
        done = threading.Event()

        def enumerate_cameras(probe_hardware=False):
            self.calls += 1
            done.set()
            return [CameraInfo(0, "Test Cam")]

        self.enter = [
            mock.patch("ui.controllers.camera_controller.CameraManager.enumerate_cameras", side_effect=enumerate_cameras),
            mock.patch.object(cc, "get_hardware_snapshot", side_effect=lambda: snapshot[0]),
        ]
        for p in self.enter:
            p.start()
            self.addCleanup(p.stop)
        return cc, done

    @staticmethod
    def _wait_idle(cc):
        deadline = time.monotonic() + 3.0
        while cc._is_refreshing_cams and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_periodic_check_does_not_repeat_the_startup_discovery(self):
        snapshot = [("USB\\VID_046D",)]
        cc, done = self._controller(snapshot)
        self.assertTrue(cc.refresh_cameras_async())
        self.assertTrue(done.wait(3.0))
        self._wait_idle(cc)
        self.assertFalse(cc.check_hardware_changes())  # same devices: no second discovery
        snapshot[0] = ("USB\\VID_046D", "USB\\VID_05A9")
        self.assertTrue(cc.check_hardware_changes())    # a device was plugged in
        self.assertEqual(self.calls, 1)

    def test_session_end_rediscovers_only_after_a_hardware_change(self):
        snapshot = [("USB\\VID_046D",)]
        cc, _done = self._controller(snapshot)
        cc.refresh_cameras()
        self.assertFalse(cc.refresh_cameras_if_changed())
        self.assertEqual(self.calls, 1)
        snapshot[0] = ()
        self.assertTrue(cc.refresh_cameras_if_changed())
        self._wait_idle(cc)
        self.assertEqual(self.calls, 2)

    def test_discovery_log_has_no_empty_resolution_count(self):
        from sensor.camera_manager import CameraInfo
        from sensor.session_logger import SessionLogger

        logger = SessionLogger.__new__(SessionLogger)
        seen = []
        logger.log_event = lambda level, cat, msg: seen.append(msg)
        logger.log_camera_discovery([CameraInfo(1, "PlayStation 4 Camera", is_pscam=True)])
        self.assertIn("[1] PlayStation 4 Camera (PlayStation 4 Camera)", seen[0])
        self.assertNotIn("Resolutions", seen[0])


if __name__ == "__main__":
    unittest.main()
