"""
Tests for Background Mode (system tray; replaces Insta-Open):
  - `background_mode_enabled` setting (default off) and one-time migration from `insta_open_enabled`
  - Settings -> General toggle
  - Just Dance opening wakes a headless session once the device is ready; closing it stops the session
  - No window is ever shown by a wake, a failed start or a session ending; the X hides to the tray
  - Headless camera session runs without creating any OpenCV window
All inputs are synthetic: no camera, game, tray host or MediaPipe model is used.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sensor.config_manager import ConfigManager


class _FakeTray:
    """Stands in for ui.tray.BackgroundTray (offscreen Qt has no system tray)."""

    def __init__(self):
        self.status = ("Idle", False)
        self.notes = []
        self.visible = False

    def set_status(self, text, tracking=False):
        self.status = (text, bool(tracking))

    def notify(self, title, message, warning=False):
        self.notes.append((title, message, warning))

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False


class TestBackgroundModeConfig(unittest.TestCase):
    def test_default_off_and_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(path))
            self.assertFalse(bool(cm.config.get("background_mode_enabled", True)))
            cm.config["background_mode_enabled"] = True
            cm.save()
            self.assertTrue(ConfigManager(config_path=str(path)).config["background_mode_enabled"])

    def test_insta_open_choice_is_carried_over_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"insta_open_enabled": True}), encoding="utf-8")
            cm = ConfigManager(config_path=str(path))
            self.assertTrue(cm.config["background_mode_enabled"])
            self.assertNotIn("insta_open_enabled", cm.config)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("insta_open_enabled", saved)
            self.assertTrue(saved["background_mode_enabled"])


class TestBackgroundModeWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from ui import LegacySensorGUI

        self.win = LegacySensorGUI(auto_discover=False)
        self.win.hide()
        self.tray = _FakeTray()
        self.win._tray = self.tray
        self.win._background_mode = True
        self.win.cfg["camera_mode"] = "pscam"
        self.win._current_pscam_state = "READY"

    def tearDown(self):
        self.win._quit_requested = True
        self.win.close()
        self.app.setQuitOnLastWindowClosed(True)

    def test_settings_toggle_exists_and_persists(self):
        win = self.win
        self.assertTrue(hasattr(win, "chk_background_mode"))
        self.assertFalse(hasattr(win, "chk_insta_open"))
        orig = bool(win.cfg.get("background_mode_enabled", False))
        with mock.patch.object(win, "_save_settings"), mock.patch.object(win, "_enable_background_mode"), \
                mock.patch.object(win, "_disable_background_mode"):
            win.chk_background_mode.setChecked(not orig)
            self.assertEqual(bool(win.cfg["background_mode_enabled"]), not orig)
            win.chk_background_mode.setChecked(orig)

    def test_game_open_wakes_headless_session_without_any_window(self):
        win = self.win
        with mock.patch.object(win, "_start_tracking") as m_start:
            win._on_game_status(True, "Legacy.exe", 1234)
            m_start.assert_called_once_with(headless=True)
        self.assertTrue(win._bg_session)
        self.assertFalse(win.isVisible())

    def test_wake_waits_for_the_camera_then_starts(self):
        win = self.win
        win._current_pscam_state = "BOOTLOADER_UPLOADING"
        with mock.patch.object(win, "_start_tracking") as m_start:
            win._on_game_status(True, "Legacy.exe", 1234)
            m_start.assert_not_called()
            self.assertTrue(win._bg_wake_pending)
            self.assertIn("Starting PS4 Camera", self.tray.status[0])
            # Camera re-enumerates after the firmware upload, then comes up READY
            win._apply_pscam_state({"state": "DISCONNECTED"})
            m_start.assert_not_called()
            win._apply_pscam_state({"state": "READY"})
            m_start.assert_called_once_with(headless=True)
        self.assertFalse(win.isVisible())

    def test_wake_gives_up_in_the_tray_not_the_menu(self):
        win = self.win
        win._current_pscam_state = "DISCONNECTED"
        with mock.patch.object(win, "_start_tracking") as m_start:
            win._on_game_status(True, "Legacy.exe", 1234)
            win._bg_wake_deadline = time.monotonic() - 1.0
            win._try_background_wake()
            m_start.assert_not_called()
        self.assertFalse(win._bg_wake_pending)
        self.assertEqual(self.tray.status, ("Idle", False))
        self.assertTrue(any("not found" in n[0] for n in self.tray.notes))
        self.assertFalse(win.isVisible())

    def test_game_closed_stops_background_session_and_stays_hidden(self):
        win = self.win
        win._bg_session = True
        with mock.patch.object(type(win), "is_tracking_active", new_callable=mock.PropertyMock, return_value=True), \
                mock.patch.object(win.controller, "stop_tracking") as m_stop:
            win._on_game_status(False, "Legacy.exe", 1234)
            m_stop.assert_called_once()
        with mock.patch.object(win, "_refresh_cameras_async"), mock.patch.object(win, "_update_pscam_status"):
            win._on_tracking_finished(True, "")
        self.assertFalse(win._bg_session)
        self.assertEqual(self.tray.status, ("Idle", False))
        self.assertFalse(win.isVisible())

    def test_game_closed_leaves_a_menu_started_session_alone(self):
        win = self.win
        win._bg_session = False
        with mock.patch.object(type(win), "is_tracking_active", new_callable=mock.PropertyMock, return_value=True), \
                mock.patch.object(win.controller, "stop_tracking") as m_stop:
            win._on_game_status(False, "Legacy.exe", 1234)
            m_stop.assert_not_called()

    def test_failed_validation_reports_in_the_tray(self):
        win = self.win
        win._bg_session = True
        win._pending_headless = True
        with mock.patch("ui.mixins.tracking_handlers.QMessageBox") as m_box:
            win._on_pre_tracking_validated(False, "Camera busy", "Another app holds the camera.", "pscam")
            m_box.warning.assert_not_called()
        self.assertFalse(win._bg_session)
        self.assertTrue(any(n[0] == "Camera busy" for n in self.tray.notes))
        self.assertFalse(win.isVisible())

    def test_validated_wake_starts_headless_session(self):
        win = self.win
        win._pending_headless = True
        with mock.patch.object(win.controller, "start_tracking", return_value=True) as m_start, \
                mock.patch.object(win, "_save_settings"):
            win._on_pre_tracking_validated(True, "", "", "pscam")
            m_start.assert_called_once_with(headless=True)
        self.assertEqual(self.tray.status, ("Tracking (PS4 Camera)", True))
        self.assertFalse(win.isVisible())

    def test_phone_mode_only_notifies(self):
        win = self.win
        win.cfg["camera_mode"] = "phone_ctrl"
        with mock.patch.object(win, "_start_tracking") as m_start:
            win._on_game_status(True, "Legacy.exe", 1234)
            m_start.assert_not_called()
        self.assertTrue(any("Phone Controller" in n[1] for n in self.tray.notes))
        self.assertFalse(win.isVisible())

    def test_open_menu_does_not_wake(self):
        win = self.win
        win.show()
        with mock.patch.object(win, "_start_tracking") as m_start:
            win._on_game_status(True, "Legacy.exe", 1234)
            m_start.assert_not_called()

    def test_close_button_hides_to_tray(self):
        win = self.win
        win.show()
        win.close()
        self.assertFalse(win.isVisible())
        self.assertFalse(win._is_closing)
        self.assertTrue(win._tray_hint_shown)

    def test_background_mode_refuses_every_camera_warmup(self):
        win = self.win
        cam = win.controller.camera
        with mock.patch.object(win, "_tray_notify"):
            win._enable_background_mode(announce=False)
        self.assertFalse(cam.warmup_enabled)
        with mock.patch("ui.controllers.camera_controller.threading.Thread") as m_thread:
            cam.start_warmup_async()
            win._schedule_camera_warmup(0)
            self.assertFalse(cam._warmup_timer.isActive())
            m_thread.assert_not_called()
        win._disable_background_mode()
        self.assertTrue(cam.warmup_enabled)

    def test_hiding_to_tray_turns_everything_off(self):
        win = self.win
        warm = mock.MagicMock()
        win.controller.camera._prewarmed_camera = warm
        win.timer_device_readout = __import__("PySide6.QtCore", fromlist=["QTimer"]).QTimer(win)
        win.timer_device_readout.start(150)
        win.show()
        with mock.patch.object(win.controller.devices, "disconnect_ds4") as m_ds4:
            win.close()
            m_ds4.assert_called_once()
        deadline = time.monotonic() + 3.0
        while not warm.release.called and time.monotonic() < deadline:
            time.sleep(0.02)
        warm.release.assert_called_once()
        self.assertIsNone(win.controller.camera._prewarmed_camera)
        self.assertFalse(win.timer_device_readout.isActive())
        win._show_main_window()
        self.assertTrue(win.timer_device_readout.isActive())

    def test_background_session_end_goes_back_to_all_off(self):
        win = self.win
        win._bg_session = True
        with mock.patch.object(win, "_refresh_cameras_async"), mock.patch.object(win, "_update_pscam_status"), \
                mock.patch.object(win, "_enter_background_idle") as m_idle:
            win._on_tracking_finished(True, "")
            m_idle.assert_called_once()

    def test_a_selected_webcam_is_held_in_standby_so_the_game_cannot_take_it(self):
        """Legacy Lab opens a webcam by itself (December 2026 update); if it gets there first the session sees
        0-1 frames/s. With the webcam selected, Background Mode keeps it open from the tray."""
        win = self.win
        cam = win.controller.camera
        win.cfg["camera_mode"] = "webcam"
        with mock.patch.object(win, "_tray_notify"), mock.patch.object(cam, "schedule_warmup") as m_sched:
            win._enable_background_mode(announce=False)
            self.assertTrue(cam.warmup_enabled)
            m_sched.assert_called()
        warm = mock.MagicMock()
        cam._prewarmed_camera = warm
        with mock.patch.object(cam, "schedule_warmup") as m_sched, \
                mock.patch.object(win.controller.devices, "disconnect_ds4"):
            win._enter_background_idle()          # hidden to the tray, or a session just ended
            m_sched.assert_called()
        warm.release.assert_not_called()
        self.assertIs(cam._prewarmed_camera, warm, "the webcam stays open")

    def test_webcam_hold_can_be_turned_off_and_ends_when_switching_device(self):
        win = self.win
        cam = win.controller.camera
        win.cfg["camera_mode"] = "webcam"
        win.cfg["webcam_hold_in_background"] = False
        with mock.patch.object(win, "_tray_notify"):
            win._enable_background_mode(announce=False)
        self.assertFalse(cam.warmup_enabled)
        win.cfg["webcam_hold_in_background"] = True
        win._sync_background_webcam_hold()
        self.assertTrue(cam.warmup_enabled)
        with mock.patch.object(win, "_save_settings"):
            win._set_mode("pscam", animate=False, persist=False)
        self.assertFalse(cam.warmup_enabled, "the PS4 Camera stays off in the tray as before")

    def test_the_webcam_opened_at_launch_becomes_the_warm_camera(self):
        """Legacy Lab takes a webcam 4-5 s after it opens; the hold starts before the window is built."""
        from ui.controllers import camera_controller as cc
        cfg = {"background_mode_enabled": True, "camera_mode": "webcam", "webcam_preset": "640x480 @ 30 FPS"}
        self.assertIsNone(cc.early_webcam_hold_params({**cfg, "camera_mode": "pscam"}))
        self.assertIsNone(cc.early_webcam_hold_params({**cfg, "webcam_hold_in_background": False}))
        self.assertIsNone(cc.early_webcam_hold_params({**cfg, "background_mode_enabled": False}))
        fake = mock.MagicMock()
        with mock.patch.object(cc, "LatestFrameCamera", return_value=fake) as m_cam:
            self.assertTrue(cc.start_early_webcam_hold(cfg))
            self.assertTrue(m_cam.call_args.kwargs["is_prewarming"])
            cam = self.win.controller.camera
            cam._prewarmed_camera = None
            taken = cam.take_prewarmed_camera(wait_s=2.0)
        self.assertIs(taken, fake, "the session adopts the camera opened at launch")
        fake.release.assert_not_called()

    def test_a_cancelled_launch_hold_releases_its_camera(self):
        from ui.controllers import camera_controller as cc
        cfg = {"background_mode_enabled": True, "camera_mode": "webcam"}
        fake = mock.MagicMock()
        with mock.patch.object(cc, "LatestFrameCamera", return_value=fake):
            cc.start_early_webcam_hold(cfg)
            cc._EARLY_HOLD["thread"].join(2.0)
            self.win.controller.camera.cancel_warmup(sync=False)
        fake.release.assert_called_once()

    def test_menu_started_session_still_returns_to_menu(self):
        win = self.win
        win._bg_session = False
        with mock.patch.object(win, "_refresh_cameras_async"), mock.patch.object(win, "_update_pscam_status"):
            win._on_tracking_finished(True, "")
        self.assertTrue(win.isVisible())


@unittest.skipUnless(__import__("sys").platform == "win32", "Win32 process list")
class TestIdleGameWatch(unittest.TestCase):
    def test_ticks_between_full_scans_skip_the_snapshot(self):
        from sensor.kinect_emulator import KinectEmulatorDaemon

        daemon = KinectEmulatorDaemon.__new__(KinectEmulatorDaemon)
        daemon._pid_names = {}
        daemon._last_full_scan = 0.0
        snap = {100: "explorer.exe", 200: "Legacy.exe"}
        with mock.patch.object(daemon, "_snapshot_process_names", return_value=dict(snap)) as m_snap, \
                mock.patch.object(daemon, "_list_pids", return_value=[100, 200, 300]), \
                mock.patch.object(daemon, "_process_name", return_value="JustDance.exe") as m_name, \
                mock.patch.object(daemon, "_is_process_terminated", return_value=False):
            first = daemon._scan_for_game_processes()
            self.assertEqual(m_snap.call_count, 1)
            self.assertEqual([m["pid"] for m in first], [200])
            second = daemon._scan_for_game_processes()   # within FULL_SCAN_INTERVAL_S: PID list only
            self.assertEqual(m_snap.call_count, 1)
            m_name.assert_called_once_with(300)          # only the new PID is named
            self.assertEqual(sorted(m["pid"] for m in second), [200, 300])
            daemon._last_full_scan -= daemon.FULL_SCAN_INTERVAL_S
            daemon._scan_for_game_processes()
            self.assertEqual(m_snap.call_count, 2)


class TestHeadlessSession(unittest.TestCase):
    def test_camera_session_runs_without_opencv_windows(self):
        import sensor.tracking_session as ts
        from tests.test_session_and_ps4_backend import _FakeMultiResult, _FakePoseSlot

        stop_event = threading.Event()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        reads = {"n": 0}

        class _FakeCamera:
            running = True
            fps = 30.0
            actual_w = 640
            actual_h = 480
            active_backend = "mock"
            is_pscam = False

            def read(self, only_new=False):
                reads["n"] += 1
                if reads["n"] >= 3:
                    stop_event.set()
                return True, frame, 30.0

            def get_frame(self):
                return self.read()[1], None, 30.0

            def read_stereo(self, only_new=False):
                return None

            def get_stereo_pair(self):
                return None, None

            def release(self):
                self.running = False

        tracker = mock.MagicMock()
        tracker.slots = [_FakePoseSlot(), _FakePoseSlot()]
        tracker.calibrator = tracker.slots[0].calibrator
        tracker.process_frame_multi.return_value = _FakeMultiResult()
        cfg = {"camera_mode": "webcam", "camera_index": 0, "webcam_preset": "640x480 @ 30 FPS",
               "emulate_kinect_enabled": False, "max_players": 1, "pose_model": "lite"}

        with (
            mock.patch.object(ts, "LatestFrameCamera", return_value=_FakeCamera()),
            mock.patch.object(ts, "get_kinect_bridge", return_value=mock.MagicMock()),
            mock.patch.object(ts, "set_high_resolution_timer"),
            mock.patch.object(ts, "set_realtime_process_qos"),
            mock.patch("skalitz.engine.tracker.PoseTracker", return_value=tracker),
            mock.patch.object(ts.cv2, "namedWindow") as m_named,
            mock.patch.object(ts.cv2, "imshow") as m_show,
            mock.patch.object(ts.cv2, "waitKey", return_value=255) as m_key,
        ):
            ok = ts.run_tracking_session(cfg, stop_event=stop_event, headless=True)

        self.assertTrue(ok)
        self.assertGreaterEqual(reads["n"], 3)
        m_named.assert_not_called()
        m_show.assert_not_called()
        m_key.assert_not_called()


if __name__ == "__main__":
    unittest.main()
