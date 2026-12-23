"""
Tests for tracking on slow PCs and the faster tray start:
  - MediaPipe backend: low-FPS thresholds (1P only) and rebuilding just the main landmarker
  - Tracker: low pose rate assist switches on/off with hysteresis and never flaps
  - Warm re-acquisition: a dancer lost moments ago is taken back near the same place with the tracking
    gate (close to the camera, legs out of the picture), while elsewhere the strict gate still applies
  - Performance preset turns Eco Mode on; turning Eco off makes the preset Custom
  - Background Mode: the launch-time tray icon is adopted by the window, or removed if unused
All inputs are synthetic: no camera, game or tray host is used.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from skalitz.types import RawPoseDetection


class _LM:
    def __init__(self, x, y, visibility=0.90, presence=0.90):
        self.x, self.y, self.z = x, y, 0.0
        self.visibility, self.presence = visibility, presence


def _close_up_dancer(dx: float = 0.0):
    """Dancer close to the camera with the legs out of the picture (as in a slow-PC session log)."""
    lm = [_LM(0.50 + dx, 0.18) for _ in range(33)]  # face points, clearly visible
    lm[0] = _LM(0.50 + dx, 0.18)
    lm[11] = _LM(0.30 + dx, 0.35)
    lm[12] = _LM(0.70 + dx, 0.35)
    lm[13] = _LM(0.20 + dx, 0.55, 0.40, 0.20)
    lm[14] = _LM(0.80 + dx, 0.55, 0.40, 0.20)
    lm[15] = _LM(0.15 + dx, 0.75, 0.40, 0.20)
    lm[16] = _LM(0.85 + dx, 0.75, 0.40, 0.20)
    lm[23] = _LM(0.40 + dx, 0.95, 0.30, 0.10)
    lm[24] = _LM(0.60 + dx, 0.95, 0.30, 0.10)
    for i in (25, 26, 27, 28, 29, 30, 31, 32):
        lm[i] = _LM(0.50 + dx, 1.10, 0.05, 0.05)
    return lm


class _FakeBackend:
    def __init__(self):
        self.low_fps_tracking = False
        self.calls = []
        self.detector = object()

    def set_low_fps_tracking(self, enabled):
        enabled = bool(enabled)
        if enabled == self.low_fps_tracking:
            return False
        self.low_fps_tracking = enabled
        self.calls.append(enabled)
        return True

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def close(self):
        pass


def _tracker(cfg=None):
    from skalitz.engine.tracker import SkalitzTracker

    return SkalitzTracker(backend=_FakeBackend(), max_players=1, cfg=dict(cfg or {"stereo_mode": "disabled"}))


class TestPremise(unittest.TestCase):
    def test_close_up_fails_only_the_strict_gate(self):
        from skalitz.vision.player_reid import is_plausible_human_dancer

        lm = _close_up_dancer()
        strict_ok, strict_score = is_plausible_human_dancer(lm, w=640, h=480, acquiring=True)
        track_ok, _ = is_plausible_human_dancer(lm, w=640, h=480, acquiring=False)
        self.assertFalse(strict_ok)
        self.assertLess(strict_score, 4.6)
        self.assertTrue(track_ok)


class TestBackendLowFpsThresholds(unittest.TestCase):
    def test_low_fps_thresholds_and_rebuild(self):
        try:
            from pose_backends.mediapipe.backend import MediaPipePoseBackend
        except Exception as exc:  # pragma: no cover - mediapipe missing
            self.skipTest(f"MediaPipe unavailable: {exc}")
        be = MediaPipePoseBackend(model_variant="full", max_players=1, use_segmentation=False)
        try:
            self.assertFalse(be.low_fps_tracking)
            normal = (be._det_c, be._pres_c, be._track_c)
            self.assertGreaterEqual(normal[1], 0.50)
            first = be.detector
            self.assertTrue(be.set_low_fps_tracking(True))
            self.assertIsNot(be.detector, first)
            self.assertAlmostEqual(be._pres_c, 0.38)
            self.assertAlmostEqual(be._track_c, 0.30)
            self.assertAlmostEqual(be._det_c, normal[0], msg="finding a new person keeps its threshold")
            self.assertFalse(be.set_low_fps_tracking(True), "same state does not rebuild")
            # Kept across a settings reconfigure
            be.reconfigure(max_players=1, detection_confidence=0.5, use_segmentation=False)
            self.assertAlmostEqual(be._pres_c, 0.38)
            self.assertTrue(be.set_low_fps_tracking(False))
            self.assertEqual((be._det_c, be._pres_c, be._track_c), normal)
        finally:
            be.close()

    def test_factory_turns_it_on_with_eco_mode(self):
        captured = {}

        class _Spy:
            def __init__(self, **kw):
                captured.update(kw)

        with mock.patch("pose_backends.mediapipe.backend.MediaPipePoseBackend", _Spy):
            from pose_backends import create_pose_backend

            create_pose_backend({"low_end_mode": True})
            self.assertTrue(captured["low_fps_tracking"])
            create_pose_backend({"low_end_mode": False})
            self.assertFalse(captured["low_fps_tracking"])
            create_pose_backend({"low_end_mode": True, "low_fps_tracking_assist": False})
            self.assertFalse(captured["low_fps_tracking"])


class TestLowFpsAssist(unittest.TestCase):
    def _feed(self, tr, dt, t0, seconds):
        t = t0
        while t < t0 + seconds:
            tr._update_low_fps_assist(dt, t)
            t += dt
        return t

    def test_switches_on_after_hold_and_back_without_flapping(self):
        tr = _tracker()
        be = tr.backend
        t = self._feed(tr, 1.0 / 30.0, 100.0, 5.0)
        self.assertEqual(be.calls, [], "30 poses/s never switches")
        t = self._feed(tr, 0.14, t, 2.0)
        self.assertEqual(be.calls, [], "waits LOW_FPS_ON_HOLD_S of a low rate")
        t = self._feed(tr, 0.14, t, 6.0)
        self.assertEqual(be.calls, [True])
        # Fast again at once, but a switch rebuilds the landmarker: not before LOW_FPS_MIN_SWITCH_S
        t_on = t
        t = self._feed(tr, 1.0 / 30.0, t, 12.0)
        self.assertEqual(be.calls, [True])
        t = self._feed(tr, 1.0 / 30.0, t, 15.0)
        self.assertEqual(be.calls, [True, False])
        self.assertGreaterEqual(t - t_on, tr.LOW_FPS_MIN_SWITCH_S)

    def test_disabled_by_config(self):
        tr = _tracker({"stereo_mode": "disabled", "low_fps_tracking_assist": False})
        self._feed(tr, 0.14, 100.0, 10.0)
        self.assertEqual(tr.backend.calls, [])


class TestWarmReacquire(unittest.TestCase):
    def test_anchor_radius_grows_and_expires(self):
        tr = _tracker()
        tr._remember_warm_anchor(_close_up_dancer(), 100.0)
        x, y, r = tr._warm_reacquire_anchor(101.0)
        self.assertAlmostEqual(x, 0.50)
        self.assertAlmostEqual(y, 0.35)
        self.assertAlmostEqual(r, tr.WARM_RADIUS_BASE + tr.WARM_RADIUS_PER_S)
        self.assertAlmostEqual(tr._warm_reacquire_anchor(103.0)[2], tr.WARM_RADIUS_MAX)
        self.assertIsNone(tr._warm_reacquire_anchor(100.0 + tr.WARM_REACQUIRE_S + 0.5))
        self.assertIsNone(tr._warm_anchor_1p, "an expired anchor is forgotten")
        tr._remember_warm_anchor(_close_up_dancer(), 200.0)
        tr.cfg["warm_reacquire_enabled"] = False
        self.assertIsNone(tr._warm_reacquire_anchor(200.5))

    def test_close_up_dancer_is_taken_back_only_near_where_they_were(self):
        tr = _tracker()
        det = RawPoseDetection(world_landmarks=[(0.0, 0.0, 0.0)] * 33, norm_landmarks=_close_up_dancer(), segmentation_mask=None)
        strict, _, _, _ = tr._extract_valid_candidates([det], 640, 480, acquiring=True)
        self.assertEqual(strict, [], "empty-room gate refuses the close-up")
        near, _, _, _ = tr._extract_valid_candidates([det], 640, 480, acquiring=True, warm_anchor=(0.52, 0.36, 0.25))
        self.assertEqual(len(near), 1, "near the last position the tracking gate applies")
        far, _, _, _ = tr._extract_valid_candidates([det], 640, 480, acquiring=True, warm_anchor=(0.10, 0.90, 0.25))
        self.assertEqual(far, [], "anywhere else the strict gate still applies")

    def test_warm_pickup_is_counted_when_the_strict_gate_would_refuse(self):
        tr = _tracker()
        tr._remember_warm_anchor(_close_up_dancer(), 100.0)
        tr._note_warm_reacquire(_close_up_dancer(), 640, 480, None, 102.0)
        self.assertEqual(tr.warm_reacquires, 1)
        tr.recalibrate()
        self.assertIsNone(tr._warm_anchor_1p)


class _QtCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])


class TestPerformancePresetEco(_QtCase):
    def test_performance_turns_eco_on_and_eco_off_makes_it_custom(self):
        from ui import LegacySensorGUI

        win = LegacySensorGUI(auto_discover=False)
        try:
            with mock.patch.object(win, "_save_settings"), mock.patch.object(win, "_ensure_pose_model_async"):
                win.cfg["low_end_mode"] = False
                win._sync_low_end_toggle()
                win._select_calib_preset("balanced")
                self.assertFalse(win.cfg["low_end_mode"], "other presets leave Eco Mode alone")
                win._select_calib_preset("performance")
                self.assertTrue(win.cfg["low_end_mode"])
                self.assertTrue(win.chk_low_end_mode.isChecked())
                self.assertEqual(win.cfg["tracking_preset"], "performance")
                win.chk_low_end_mode.setChecked(False)
                self.assertFalse(win.cfg["low_end_mode"])
                self.assertEqual(win.cfg["tracking_preset"], "custom")
                self.assertEqual(win.current_calib_preset, "custom")
        finally:
            win._quit_requested = True
            win.controller.cleanup()
            win.close()


def _fake_tray_class():
    """A QObject standing in for ui.tray.BackgroundTray (offscreen Qt has no system tray)."""
    from PySide6.QtCore import QObject, Signal

    class _FakeTray(QObject):
        open_requested = Signal()
        start_requested = Signal()
        stop_requested = Signal()
        quit_requested = Signal()
        instances = []

        def __init__(self, icon=None, parent=None):
            super().__init__(parent)
            self.starting = None
            self.visible = False
            self.status = None
            _FakeTray.instances.append(self)

        @staticmethod
        def is_available():
            return True

        def set_starting(self, starting):
            self.starting = bool(starting)

        def set_status(self, text, tracking=False):
            self.status = (text, bool(tracking))

        def notify(self, *a, **k):
            pass

        def show(self):
            self.visible = True

        def hide(self):
            self.visible = False

        def is_visible(self):
            return self.visible

    return _FakeTray


class TestEarlyTray(_QtCase):
    def test_window_adopts_the_launch_time_tray(self):
        from ui import LegacySensorGUI

        early = _fake_tray_class()(None, None)
        early.set_starting(True)
        win = LegacySensorGUI(auto_discover=False, early_tray=early)
        try:
            self.assertTrue(win._enable_background_mode(announce=False))
            self.assertIs(win._tray, early)
            self.assertIsNone(win._early_tray)
            self.assertIs(early.parent(), win)
            self.assertFalse(early.starting, "the adopted icon's menu is enabled again")
            self.assertTrue(early.visible)
            self.assertEqual(early.status[0], "Idle")
            with mock.patch.object(win, "_show_main_window") as m_open:
                early.open_requested.emit()
                m_open.assert_called_once()
        finally:
            win._quit_requested = True
            win._tray = None
            win.controller.cleanup()
            win.close()

    def test_unused_launch_tray_is_hidden(self):
        from ui import LegacySensorGUI

        early = _fake_tray_class()(None, None)
        early.show()
        win = LegacySensorGUI(auto_discover=False, early_tray=early)
        try:
            win._drop_early_tray()
            self.assertFalse(early.visible)
            self.assertIsNone(win._early_tray)
        finally:
            win._quit_requested = True
            win.controller.cleanup()
            win.close()

    def test_launch_tray_only_with_background_mode(self):
        from types import SimpleNamespace
        from ui import _show_early_tray

        fake_cls = _fake_tray_class()
        app = SimpleNamespace(windowIcon=lambda: None, processEvents=lambda: None)

        class _Cfg:
            def __init__(self, on):
                self.config = {"background_mode_enabled": on}

        with mock.patch("ui.tray.BackgroundTray", fake_cls):
            with mock.patch("sensor.config_manager.ConfigManager", lambda: _Cfg(False)):
                self.assertIsNone(_show_early_tray(app))
            with mock.patch("sensor.config_manager.ConfigManager", lambda: _Cfg(True)):
                tray = _show_early_tray(app)
        self.assertIsInstance(tray, fake_cls)
        self.assertTrue(tray.visible)
        self.assertTrue(tray.starting)


if __name__ == "__main__":
    unittest.main()
