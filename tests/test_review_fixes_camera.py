"""Camera, session start and log archive: defects found in the review of 2026-12-30."""
from __future__ import annotations

import os
from pathlib import Path
import statistics
import tempfile
import time
import unittest
from unittest import mock
import zipfile

import numpy as np

from sensor import camera_capture, tracking_session
from sensor.camera_capture import LatestFrameCamera, TimestampPLL
from sensor.ps4_backend.frame_streamer import PS4CameraBackend
from sensor.session_logger import SessionLogger


class TestPictureBuffers(unittest.TestCase):
    def test_a_picture_in_use_is_not_overwritten(self):
        """The pose relay still reads a picture (and its stereo partner) while the next camera frames arrive."""
        cam = PS4CameraBackend(1280, 800, 60)
        geom = mock.Mock(eye_w=64, eye_h=40)
        cam._ensure_demuxed = lambda: True
        held = []
        for k in range(6):
            left = np.full((40, 64, 2), 10 + k, np.uint8)
            right = np.full((40, 64, 2), 60 + k, np.uint8)
            cam._left_yuy2, cam._right_yuy2, cam._latest_geom = left, right, geom
            held.append(cam._compose_selected_bgr_unlocked(left, right, "right"))
        self.assertEqual(len({id(h) for h in held}), 6)
        self.assertEqual(len(cam._secondary_mono_ring), 6)


class TestRealRate(unittest.TestCase):
    def _steps(self, nominal: float, real: float, n: int = 200) -> list[float]:
        rng = np.random.default_rng(3)
        pll = TimestampPLL(nominal)
        out = [pll.update(5.0 + k / real + rng.normal(0.0, 0.002)) for k in range(n)]
        return [1000.0 * (b - a) for a, b in zip(out[40:], out[41:], strict=False)]

    def test_webcam_slower_than_promised(self):
        for nominal, real in ((30, 20), (30, 24), (30, 25), (30, 28), (30, 30), (30, 15), (60, 60), (60, 45)):
            steps = self._steps(nominal, real)
            self.assertAlmostEqual(statistics.mean(steps), 1000.0 / real, delta=0.6, msg=f"{nominal}->{real}")
            self.assertLess(statistics.pstdev(steps), 2.0, msg=f"{nominal}->{real}")


class TestPlayStationMode(unittest.TestCase):
    def _open(self, names, bus=False):
        cam = LatestFrameCamera.__new__(LatestFrameCamera)
        cam.is_phone_cam, cam.is_pscam, cam.ps4_backend_mode, cam.camera_index = False, True, "native", 0
        cam._open_ps4_native = lambda: False
        cam._open_directshow_or_framebus = mock.Mock()
        with mock.patch.object(camera_capture, "FrameBusReader", lambda: mock.Mock(is_connected=bus)), \
                mock.patch.object(camera_capture, "get_windows_camera_names_win32", lambda: names), \
                mock.patch.object(camera_capture.os, "name", "nt"):
            cam._open_and_negotiate()
        return cam

    def test_a_webcam_never_stands_in_for_the_playstation_camera(self):
        with self.assertRaisesRegex(RuntimeError, "PlayStation 4 Camera could not be opened"):
            self._open(["Integrated Webcam"])
        self._open(["PS4 Camera (PSCam4Win)"])._open_directshow_or_framebus.assert_called_once()
        self._open([], bus=True)._open_directshow_or_framebus.assert_called_once()


class TestFailureReason(unittest.TestCase):
    def test_the_reason_reaches_the_window_once(self):
        from ui.controllers.session_controller import SessionController

        def failing(*_a, **_k):
            tracking_session._note_failure("CAMERA", "Failed to start camera", RuntimeError("camera is busy"))
            return False

        got = []
        ctl = SessionController({})
        with mock.patch.object(tracking_session, "run_tracking_session", failing), mock.patch("builtins.print"):
            ctl.start_tracking(on_finished=lambda ok, why: got.append((ok, why)))
            end = time.monotonic() + 5
            while not got and time.monotonic() < end:
                time.sleep(0.01)
        self.assertEqual(got, [(False, "camera is busy")])
        self.assertEqual(tracking_session.take_last_failure(), "")


class TestArchive(unittest.TestCase):
    def _logger(self, td: str) -> SessionLogger:
        logger = SessionLogger(Path(td))
        logger.install_exception_hooks = lambda: None
        return logger

    def test_damaged_archive_does_not_stop_the_app(self):
        with tempfile.TemporaryDirectory() as td:
            data = os.urandom(3000) + b"x" * 60000
            with zipfile.ZipFile(Path(td) / "previous_sessions.zip", "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("2026-01-01_00-00-00/session.log", data)
            raw = bytearray((Path(td) / "previous_sessions.zip").read_bytes())
            raw[200:260] = bytes(60)
            (Path(td) / "previous_sessions.zip").write_bytes(raw)
            (Path(td) / "session.log").write_text("last run", encoding="utf-8")
            logger = self._logger(td)
            logger.initialize()
            logger.close()
            self.assertEqual(len(logger.list_archived_sessions()), 1)

    def test_background_archive_leaves_the_new_session_alone(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "session.log").write_text("last run", encoding="utf-8")
            logger = self._logger(td)
            logger.initialize(archive_async=True)
            logger.log_event("INFO", "TEST", "new run")
            end = time.monotonic() + 5
            while not logger.list_archived_sessions() and time.monotonic() < end:
                time.sleep(0.02)
            time.sleep(0.05)
            logger.close()
            self.assertEqual(len(logger.list_archived_sessions()), 1)
            self.assertIn("new run", (Path(td) / "session.log").read_text(encoding="utf-8"))
            self.assertFalse(list(Path(td).glob("*_previous.*")))


if __name__ == "__main__":
    unittest.main()
