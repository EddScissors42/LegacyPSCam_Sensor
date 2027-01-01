"""
A webcam is opened by what it is, not by its number: Media Foundation, DirectShow and the app list cameras in
different orders (sensor/camera_devices_win32.py, sensor/camera_capture.py). Also covers the reasons shown when it
does not open or sends no image, and the colors of the message boxes. No real camera is opened.
"""
from __future__ import annotations

import os
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import sensor.camera_capture as cc
from sensor import tracking_session
from sensor.camera_devices_win32 import CameraDevice, device_key, find_camera_index

from tests._platform import windows_only

HP = ("HP TrueVision HD Camera", r"USB\VID_04F2&PID_B6AB&MI_00\6&1C3A&0&0000")
DROID = ("DroidCam Video", r"ROOT\MEDIA\0000")
HP_DEV, DROID_DEV = (CameraDevice(n, device_key(i)) for n, i in (HP, DROID))


class _Cap:
    """Fake VideoCapture; `accepts` holds the (api, index) pairs that open, `frames` whether read() works."""

    accepts: set = set()
    opened: list = []
    frames = True

    def __init__(self, index, api=cv2.CAP_ANY):
        _Cap.opened.append((api, index))
        self._open = (api, index) in _Cap.accepts

    def isOpened(self):
        return self._open

    def set(self, *_a):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FPS: 30}.get(prop, 0)

    def read(self):
        time.sleep(0.002)
        return (True, np.full((480, 640, 3), 80, np.uint8)) if _Cap.frames else (False, None)

    def release(self):
        self._open = False


class TestDeviceMatch(unittest.TestCase):
    def test_instance_id_and_interface_paths_give_one_key(self):
        iriun = r"ROOT\DEVGEN\{2C7F134B-1E7A-C443-93FB-6A633165C004}"
        for instance_id in (HP[1], DROID[1], iriun):
            path = "\\\\?\\" + instance_id.replace("\\", "#")
            for guid in ("{e5323777-f976-4f5b-9b55-b94699c46e44}", "{65e8773d-8f56-11d0-a3b9-00a0c9223196}"):
                self.assertEqual(device_key(f"{path}#{guid}\\global"), device_key(instance_id))
        self.assertEqual(device_key(""), "")

    def test_path_first_then_name(self):
        twin_a, twin_b = CameraDevice("USB Camera", "usb#1"), CameraDevice("USB Camera", "usb#2")
        self.assertEqual(find_camera_index(twin_b, [twin_a, twin_b]), 1)
        self.assertEqual(find_camera_index(HP_DEV, [DROID_DEV, HP_DEV._replace(key="usb#other#port")]), 1)
        self.assertIsNone(find_camera_index(DROID_DEV, [HP_DEV]))
        self.assertEqual(find_camera_index(twin_b, [twin_a]), 0)
        self.assertIsNone(find_camera_index(twin_b, [twin_a], {twin_a.key}), "the other webcam of the same model")
        self.assertIsNone(find_camera_index(CameraDevice("", ""), [CameraDevice("", "")]))


@windows_only("Media Foundation and DirectShow lists")
class TestWebcamOpen(unittest.TestCase):
    def setUp(self):
        _Cap.opened, _Cap.accepts, _Cap.frames = [], set(), True
        self.app_list = [HP, DROID]
        self.lists = {"MSMF": [HP_DEV, DROID_DEV], "DSHOW": [DROID_DEV, HP_DEV]}
        self.privacy, self.log = "", []
        for target, name, value in (
            (cc.cv2, "VideoCapture", _Cap),
            (cc, "get_windows_camera_devices_win32", lambda: self.app_list),
            (cc, "list_backend_cameras", lambda backend: self.lists[backend]),
            (cc, "camera_privacy_block", lambda: self.privacy),
            (cc.LatestFrameCamera, "_log_camera_event", staticmethod(lambda lv, msg: self.log.append((lv, msg)))),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _open(self, index: int, threaded: bool = False, **kwargs) -> cc.LatestFrameCamera:
        if threaded:
            cam = cc.LatestFrameCamera(index, **kwargs)
        else:
            with mock.patch.object(cc.LatestFrameCamera, "_start_capture_thread", lambda _self: None):
                cam = cc.LatestFrameCamera(index, **kwargs)
        self.addCleanup(cam.release)
        return cam

    def test_directshow_gets_its_own_number_for_the_same_camera(self):
        _Cap.accepts = {(cv2.CAP_DSHOW, 0), (cv2.CAP_DSHOW, 1)}
        cam = self._open(1)
        self.assertEqual(_Cap.opened, [(cv2.CAP_MSMF, 1), (cv2.CAP_DSHOW, 0)])
        self.assertEqual(cam._webcam_backend_name, "DSHOW")
        self.assertIn('"DroidCam Video") [DSHOW #0', self.log[-1][1])

    def test_another_camera_never_stands_in(self):
        _Cap.accepts = {(cv2.CAP_DSHOW, 0), (cv2.CAP_DSHOW, 1), (cv2.CAP_ANY, 1)}
        self.lists = {"MSMF": [HP_DEV], "DSHOW": [HP_DEV]}
        with self.assertRaisesRegex(RuntimeError, 'Could not open "DroidCam Video"'):
            self._open(1)
        self.assertEqual(_Cap.opened, [])
        self.assertIn("MSMF: not listed; DSHOW: not listed", self.log[-1][1])

    def test_refusal_logs_every_backend_and_names_the_privacy_switch(self):
        self.privacy = "Let desktop apps access your camera"
        with self.assertRaises(RuntimeError) as caught:
            self._open(1)
        self.assertIn('turn on "Let desktop apps access your camera"', str(caught.exception))
        level, line = self.log[-1]
        self.assertEqual(level, "ERROR")
        self.assertRegex(line, r"MSMF #1: refused after \d+ ms; DSHOW #0: refused after \d+ ms")

    def test_unknown_camera_or_unreadable_list_keeps_the_plain_number(self):
        self.app_list = []
        with self.assertRaisesRegex(RuntimeError, "Could not open camera 0"):
            self._open(0)
        self.assertEqual(_Cap.opened, [(cv2.CAP_MSMF, 0), (cv2.CAP_DSHOW, 0), (cv2.CAP_ANY, 0)])
        _Cap.opened, self.app_list, self.lists = [], [HP, DROID], {"MSMF": None, "DSHOW": None}
        with self.assertRaises(RuntimeError):
            self._open(1)
        self.assertEqual(_Cap.opened, [(cv2.CAP_MSMF, 1), (cv2.CAP_DSHOW, 1)])

    def test_recovery_after_unplugging_does_not_take_the_next_camera(self):
        _Cap.accepts = {(cv2.CAP_MSMF, 0)}
        cam = self._open(0)
        self.app_list, self.lists = [DROID], {"MSMF": [DROID_DEV], "DSHOW": [DROID_DEV]}
        _Cap.opened = []
        self.assertFalse(cam._recover_webcam_stream(reason="test"))
        self.assertEqual(_Cap.opened, [])
        self.assertIsNone(cam.cap)

    def test_no_first_image_is_reported_only_after_the_fallback_had_its_chance(self):
        _Cap.accepts, _Cap.frames = {(cv2.CAP_MSMF, 1), (cv2.CAP_DSHOW, 0)}, False
        cam = self._open(1)
        cam._first_frame_wait_from -= 20.0
        self.assertFalse(cam.first_frame_overdue(), "Media Foundation may still hold the first read")
        cam._webcam_backend_name = "DSHOW"
        cam._first_fallback_running = True
        self.assertFalse(cam.first_frame_overdue(), "DirectShow is being opened right now")
        cam._first_fallback_running = False
        self.assertTrue(cam.first_frame_overdue())
        cam.is_prewarming = True
        self.assertFalse(cam.first_frame_overdue())
        cam.activate_live()
        self.assertFalse(cam.first_frame_overdue(), "the wait starts again when the session takes the camera")
        cam._live_since -= cam.FIRST_FRAME_MAX_S
        self.assertTrue(cam.first_frame_overdue())
        cam.frame_seq = 1
        self.assertFalse(cam.first_frame_overdue())

    def test_media_foundation_gets_a_second_chance_when_directshow_lacks_the_camera(self):
        _Cap.accepts = {(cv2.CAP_MSMF, 1)}
        self.lists["DSHOW"] = [HP_DEV]
        cam = self._open(1)
        _Cap.opened = []
        self.assertTrue(cam._recover_webcam_stream(prefer_dshow=True, reason="msmf_no_first_frame"))
        self.assertEqual((_Cap.opened, cam._webcam_backend_name), ([(cv2.CAP_MSMF, 1)], "MSMF"))

    def test_time_spent_opening_does_not_count_as_waiting_for_an_image(self):
        _Cap.accepts = {(cv2.CAP_MSMF, 1)}
        with mock.patch.object(cc.LatestFrameCamera, "FIRST_FRAME_MAX_S", 0.2), \
                mock.patch.object(cc.LatestFrameCamera, "_identify_device", lambda _self: time.sleep(0.3)):
            self.assertFalse(self._open(1).first_frame_overdue())

    def test_silent_camera_goes_through_directshow_and_then_gives_up(self):
        _Cap.accepts, _Cap.frames = {(cv2.CAP_MSMF, 1), (cv2.CAP_DSHOW, 0)}, False
        with mock.patch.object(cc.LatestFrameCamera, "FIRST_FRAME_TIMEOUT_S", 0.3):
            cam = self._open(1, threaded=True)
            cam._open_ts -= 2.5
            end = time.monotonic() + 5.0
            while not cam.first_frame_overdue() and time.monotonic() < end:
                time.sleep(0.01)
            self.assertTrue(cam.first_frame_overdue())
        self.assertEqual(_Cap.opened, [(cv2.CAP_MSMF, 1), (cv2.CAP_DSHOW, 0)])
        self.assertEqual(cam.no_image_message(), '"DroidCam Video" opened but sent no image.')


class TestSessionWithoutImage(unittest.TestCase):
    def _run(self, overdue) -> tuple[bool, str]:
        session = tracking_session._CameraTrackingSession.__new__(tracking_session._CameraTrackingSession)
        session.camera = SimpleNamespace(first_frame_overdue=lambda: overdue, no_image_message=lambda: "no image")
        session._resolve_settings = session._print_banner = session._teardown = lambda: None
        session._setup = lambda _cam: True
        session._loop = lambda: session._camera_sent_no_image()
        tracking_session.take_last_failure()
        with mock.patch("builtins.print"):
            return session.run(), tracking_session.take_last_failure()

    def test_the_session_fails_with_the_reason(self):
        self.assertEqual(self._run(True), (False, "no image"))
        self.assertEqual(self._run(False), (True, ""))


class TestMessageBoxColors(unittest.TestCase):
    def test_text_and_buttons_stay_readable_whatever_windows_uses(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QPushButton
        from ui.styles import build_main_stylesheet

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        for dark, text in ((False, "#000000"), (True, "#f1f5f9")):
            win = QMainWindow()
            win.setStyleSheet(build_main_stylesheet("Inter Tight", "National Park", "", dark_mode=dark))
            box = QMessageBox(QMessageBox.Icon.Critical, "t", "text",
                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, win)
            box.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            box.show()
            widgets = [w for w in box.findChildren(QLabel) if w.text()] + box.findChildren(QPushButton)
            self.assertGreaterEqual(len(widgets), 3)
            for w in widgets:
                self.assertEqual(w.palette().color(w.foregroundRole()).name(), text)
            light = box.palette().color(box.backgroundRole()).lightness()
            self.assertEqual(light > 128, not dark)
            box.close()
            win.deleteLater()


if __name__ == "__main__":
    unittest.main()
