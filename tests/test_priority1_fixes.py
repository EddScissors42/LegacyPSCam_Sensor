"""
Regression unit tests for Priority 1 fixes:
  - skalitz lazy export completeness (STEREO_MODE_FULL_DEPTH)
  - LatestFrameCamera.read_left_mono() EYE_RIGHT NameError fix
  - PhoneControllerServer firewall rule delegation & isolation from PhoneCameraServer
  - Qt 6 UI fixes: SlidingStackedWidget interruption, UpdateDialog close cancellation,
    CreditsInfoPage Full AI copy, Phone Camera startup labels, Dark Mode card_phone_ctrl
  - Strict odd-seq-first seqlock write ordering in Kinect shared memory channels
  - Tear-free PSMoveSharedMemory.read_feedback() seqlock verification
"""
import os
import struct
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests._platform import windows_only

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class _RecordingMmapProxy:
    """Wraps a real mmap object and records (seek_pos, written_bytes) operations."""

    def __init__(self, real_mm):
        self._mm = real_mm
        self._pos = 0
        self.ops = []

    def seek(self, pos):
        self._pos = int(pos)
        return self._mm.seek(pos)

    def write(self, data):
        raw = bytes(data)
        self.ops.append((self._pos, raw))
        self._pos += len(raw)
        return self._mm.write(data)

    def close(self):
        return self._mm.close()

    def __getitem__(self, item):
        return self._mm[item]


class TestPriority1CoreFixes(unittest.TestCase):
    def test_skalitz_all_lazy_exports_resolve(self):
        import skalitz

        self.assertIn("STEREO_MODE_FULL_DEPTH", skalitz._LAZY_EXPORTS)
        self.assertNotIn("STEREO_MODE_DEPTH_SILHOUETTE", skalitz._LAZY_EXPORTS)
        for name in skalitz._LAZY_EXPORTS:
            obj = getattr(skalitz, name)
            self.assertIsNotNone(obj, f"skalitz.{name} resolved to None")
        self.assertEqual(skalitz.STEREO_MODE_FULL_DEPTH, "full_depth")

    def test_camera_read_left_mono_eye_right_no_nameerror(self):
        from sensor.camera_capture import LatestFrameCamera
        from sensor.ps4_backend import EYE_RIGHT

        cam = LatestFrameCamera.__new__(LatestFrameCamera)
        cam.lock = threading.Lock()
        cam.ps4_eye = EYE_RIGHT
        expected = np.full((8, 8), 123, dtype=np.uint8)
        cam.last_read_secondary_mono = expected
        cam.ps4_backend = None

        got = cam.read_left_mono()
        self.assertIs(got, expected)

    @windows_only("Windows firewall rules")
    def test_phone_controller_firewall_rule_isolated_from_phone_camera(self):
        from sensor.phone_camera import PhoneCameraServer, _FIREWALL_RULE_NAME
        from sensor.phone_controller import (
            PhoneControllerServer,
            _PHONE_CTRL_FIREWALL_RULE_NAME,
        )

        self.assertNotEqual(_FIREWALL_RULE_NAME, _PHONE_CTRL_FIREWALL_RULE_NAME)

        captured_cmds = []

        def _fake_run(args, **_kwargs):
            captured_cmds.append(args[-1])
            return mock.MagicMock(returncode=0)

        fake_shell32 = mock.MagicMock()
        fake_shell32.IsUserAnAdmin.return_value = 1

        with mock.patch.object(sys, "platform", "win32"), \
             mock.patch("sensor.phone_camera.ctypes.windll.shell32", fake_shell32, create=True), \
             mock.patch("sensor.phone_camera.subprocess.run", side_effect=_fake_run):
            ok_ctrl, _ = PhoneControllerServer.add_windows_firewall_rule(8444)
            ok_cam, _ = PhoneCameraServer.ensure_windows_firewall_rule(8443)

        self.assertTrue(ok_ctrl)
        self.assertTrue(ok_cam)
        self.assertEqual(len(captured_cmds), 2)
        self.assertIn(f'name="{_PHONE_CTRL_FIREWALL_RULE_NAME}"', captured_cmds[0])
        self.assertIn("localport=8444", captured_cmds[0])
        self.assertIn(f'name="{_FIREWALL_RULE_NAME}"', captured_cmds[1])
        self.assertIn("localport=8443", captured_cmds[1])


class TestPriority1SeqlockFixes(unittest.TestCase):
    def _assert_odd_seq_written_first(self, ops, final_seq):
        self.assertGreaterEqual(len(ops), 3, f"Expected >= 3 mmap writes, got {ops}")
        first_pos, first_bytes = ops[0]
        last_pos, last_bytes = ops[-1]
        self.assertEqual(first_pos, 8, "First write must publish odd seq at offset 8")
        self.assertEqual(len(first_bytes), 4)
        odd_seq = struct.unpack("<I", first_bytes)[0]
        self.assertEqual(odd_seq & 1, 1, f"Expected odd seq first, got {odd_seq}")
        self.assertEqual(last_pos, 8, "Last write must commit even seq at offset 8")
        self.assertEqual(len(last_bytes), 4)
        even_seq = struct.unpack("<I", last_bytes)[0]
        self.assertEqual(even_seq & 1, 0, f"Expected even seq last, got {even_seq}")
        self.assertEqual(even_seq, (odd_seq + 1) & 0xFFFFFFFF)
        self.assertEqual(even_seq, final_seq)

    def test_kinect_channels_write_odd_seq_before_payload(self):
        from sensor.kinect_shared_memory import (
            KinectBody25SharedMemory,
            KinectCoachXSharedMemory,
            KinectMultiPoseSharedMemory,
            KinectSharedMemory,
            NEUTRAL_POSE,
        )

        pid = os.getpid()

        # 1. Pose V1 (JDP1)
        p1 = KinectSharedMemory(tagname=rf"Local\TestP1_PoseV1_{pid}")
        try:
            proxy = _RecordingMmapProxy(p1.mm)
            p1.mm = proxy
            self.assertTrue(p1.write_pose(NEUTRAL_POSE, tracked=True))
            self._assert_odd_seq_written_first(proxy.ops, p1.seq)
        finally:
            p1.close()

        # 2. Multi-Pose V2 (JDP2)
        p2 = KinectMultiPoseSharedMemory(tagname=rf"Local\TestP1_PoseV2_{pid}")
        try:
            proxy = _RecordingMmapProxy(p2.mm)
            p2.mm = proxy
            self.assertTrue(p2.write_poses([NEUTRAL_POSE, None], tracked=True))
            self._assert_odd_seq_written_first(proxy.ops, p2.seq)
        finally:
            p2.close()

        # 3. Body25 (JDB2)
        b25 = KinectBody25SharedMemory(tagname=rf"Local\TestP1_Body25_{pid}")
        try:
            proxy = _RecordingMmapProxy(b25.mm)
            b25.mm = proxy
            self.assertTrue(b25.write_bodies([{"joints": NEUTRAL_POSE}], tracked=True))
            self._assert_odd_seq_written_first(proxy.ops, b25.seq)
        finally:
            b25.close()

        # 4. CoachX (JXC1)
        cx = KinectCoachXSharedMemory(tagname=rf"Local\TestP1_CoachX_{pid}")
        try:
            proxy = _RecordingMmapProxy(cx.mm)
            cx.mm = proxy
            self.assertTrue(cx.write_coach_x(coach_x=0.35, enabled=True))
            self._assert_odd_seq_written_first(proxy.ops, cx.seq)
        finally:
            cx.close()

    def test_psmove_read_feedback_seqlock_concurrent_consistency(self):
        from sensor.psmove_shared_memory import (
            PSMoveSharedMemory,
            _FEEDBACK_FMT,
            _FEEDBACK_OFFSET,
        )

        shm = PSMoveSharedMemory(name=rf"Local\TestP1_PSMove_{os.getpid()}")
        try:
            # Default write_feedback_for_test should use an even fb_seq
            shm.write_feedback_for_test(True, (10, 20, 30), rumble=77, game_pid=999)
            fb0 = shm.read_feedback()
            self.assertEqual(fb0["fb_seq"] & 1, 0)
            self.assertEqual(fb0["led_rgb"], (10, 20, 30))
            self.assertEqual(fb0["rumble"], 77)

            # Concurrent seqlock writer vs reader: every state has RGB == (v, v, v) and rumble == v
            stop_evt = threading.Event()
            torn_errors = []

            def _writer():
                seq = 2
                v = 1
                while not stop_evt.is_set():
                    odd = (seq + 1) | 1
                    # Publish odd seq first
                    shm.shm[_FEEDBACK_OFFSET : _FEEDBACK_OFFSET + 4] = struct.pack("<I", odd)
                    payload = struct.pack(
                        _FEEDBACK_FMT, odd, 1, v, v, v, v, 1000 + v, v, v, b"\x00" * 36
                    )
                    shm.shm[_FEEDBACK_OFFSET : _FEEDBACK_OFFSET + 64] = payload
                    seq = odd + 1
                    # Commit even seq last
                    shm.shm[_FEEDBACK_OFFSET : _FEEDBACK_OFFSET + 4] = struct.pack("<I", seq)
                    v = (v % 250) + 1

            t = threading.Thread(target=_writer, daemon=True)
            t.start()
            try:
                for _ in range(400):
                    fb = shm.read_feedback()
                    if (fb["fb_seq"] & 1) == 0 and fb["game_connected"]:
                        r, g, b = fb["led_rgb"]
                        if not (r == g == b == fb["rumble"] and fb["game_pid"] == 1000 + r):
                            torn_errors.append(fb)
                            break
            finally:
                stop_evt.set()
                t.join(timeout=2.0)

            self.assertEqual(torn_errors, [], f"Torn feedback observed: {torn_errors}")
        finally:
            shm.close()


class TestPriority1QtUIFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_sliding_stacked_widget_interrupted_transition_hides_old_page(self):
        from PySide6.QtWidgets import QLabel
        from ui.widgets import SlidingStackedWidget

        stack = SlidingStackedWidget()
        try:
            stack.resize(400, 300)
            p0 = QLabel("P0")
            p1 = QLabel("P1")
            p2 = QLabel("P2")
            stack.addWidget(p0)
            stack.addWidget(p1)
            stack.addWidget(p2)
            stack.show()
            self._app.processEvents()

            self.assertTrue(stack.slide_to_index(1, duration=400))
            self._app.processEvents()
            # Interrupt mid-animation and jump to page 2
            self.assertTrue(stack.slide_to_index(2, duration=15))

            import time
            deadline = time.monotonic() + 1.5
            while stack._is_animating and time.monotonic() < deadline:
                self._app.processEvents()
                time.sleep(0.01)
            self._app.processEvents()

            self.assertFalse(stack._is_animating)
            self.assertEqual(stack.currentIndex(), 2)
            self.assertFalse(p0.isVisible())
            self.assertFalse(p1.isVisible())
            self.assertTrue(p2.isVisible())
            self.assertEqual(p0.pos().x(), 0)
            self.assertEqual(p1.pos().x(), 0)
            self.assertEqual(p2.pos().x(), 0)
        finally:
            stack.close()
            stack.deleteLater()
            self._app.processEvents()

    def test_update_dialog_close_cancels_and_guards_late_signals(self):
        from sensor.update_checker import UpdateInfo
        from ui.update_dialog import UpdateDialog

        info = UpdateInfo(
            available=True,
            latest_version="0.15.0",
            tag_name="v0.15.0",
            release_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v0.15.0",
            release_name="v0.15.0",
            release_notes="Test release",
            exe_asset_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/download/v0.15.0/LegacyPSCam.exe",
            exe_asset_size=1024,
            checksums_url="https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/download/v0.15.0/SHA256SUMS.txt",
        )

        started_evt = threading.Event()
        release_evt = threading.Event()
        worker_errors = []

        def _fake_download(_info, install_mode=None, progress_callback=None, cancel_event=None):
            started_evt.set()
            release_evt.wait(timeout=3.0)
            try:
                if progress_callback is not None:
                    progress_callback(55, "Late progress after close")
            except Exception as exc:
                worker_errors.append(exc)
            raise RuntimeError("Late failure after close")

        dlg = UpdateDialog(info, install_mode="onefile")
        try:
            with mock.patch("ui.update_dialog.download_and_stage_update", side_effect=_fake_download):
                dlg._start_download()
                self.assertTrue(started_evt.wait(timeout=2.0))
                dlg.reject()
                self.assertTrue(dlg._closed)
                self.assertTrue(dlg._cancel_event.is_set())
                release_evt.set()
                # Let background thread finish and emit guarded callbacks
                import time
                time.sleep(0.08)
                self._app.processEvents()
        finally:
            release_evt.set()
            dlg.deleteLater()
            self._app.processEvents()

        self.assertEqual(worker_errors, [])

    def test_credits_page_full_ai_copy_and_intentional_subtitle(self):
        from ui.credits_dialog import CreditsInfoPage

        page = CreditsInfoPage()
        try:
            self.assertIn("now imagine that there’s a lovely description here", page.lbl_sub.text())
            self.assertIn("Full AI", page.lbl_eng.text())
            self.assertNotIn("Lite &amp; Full", page.lbl_eng.text())
            self.assertNotIn("Lite & Full", page.lbl_eng.text())
        finally:
            page.close()
            page.deleteLater()
            self._app.processEvents()

    def test_phone_handlers_update_real_video_page_widgets(self):
        from PySide6.QtWidgets import QLabel
        from ui.mixins.phone_handlers import UIPhoneHandlersMixin

        class _DummyWin(UIPhoneHandlersMixin):
            def __init__(self):
                self.cfg = {"camera_mode": "phone_cam"}
                self._is_closing = False
                self.lbl_phone_cam_info = QLabel("Initial")
                self.lbl_phone_qr_img = QLabel()
                self.controller = mock.MagicMock()

            def _refresh_phone_cam_qr(self):
                pass

            def _update_phone_cam_status(self):
                pass

            def _update_start_button_state(self):
                pass

        win = _DummyWin()
        win._start_phone_cam_server_async()
        self.assertEqual(win.lbl_phone_cam_info.text(), "Starting secure Wi-Fi server...")
        self.assertIn("Generating TLS", win.lbl_phone_qr_img.text())

        win._on_phone_server_ready(False)
        self.assertEqual(win.lbl_phone_cam_info.text(), "Failed to start WebApp server.")
        self.assertEqual(win.lbl_phone_qr_img.text(), "Server Error")

        win._on_phone_server_ready(True)
        self.assertIn("Hand Controller or Camera Sensor", win.lbl_phone_cam_info.text())

        # Legacy Phone Camera mode (when re-enabled in Settings -> General)
        win.cfg["webapp_controller_enabled"] = False
        win._on_phone_server_ready(False)
        self.assertEqual(win.lbl_phone_cam_info.text(), "Failed to start Phone Camera server.")
        win._on_phone_server_ready(True)
        self.assertIn("same Wi-Fi", win.lbl_phone_cam_info.text())

    def test_gui_apply_theme_refreshes_card_phone_ctrl(self):
        from ui.gui_qt import LegacySensorQtGUI

        class _DummyCard:
            def __init__(self):
                self.icons_updated = 0
                self.theme_refreshed = 0

            def set_icons(self, _a, _i):
                self.icons_updated += 1

            def refresh_theme(self):
                self.theme_refreshed += 1

        # Verify card_phone_ctrl is included in _apply_theme runtime behavior
        class _DummyWin:
            pass

        win = _DummyWin()
        win.cfg = {"dark_mode": False, "camera_mode": "pscam"}
        win.font_title = "Segoe UI"
        win.font_heading = "Segoe UI"
        win.font_body = "Segoe UI"
        win.active_tab = "video"
        win.card_pscam = _DummyCard()
        win.card_webcam = _DummyCard()
        win.card_ds4 = _DummyCard()
        win.card_phone_cam = _DummyCard()
        win.card_phone_ctrl = _DummyCard()
        win.calib_cards = {}
        win._reload_buttons = []
        win._phone_ctrl_status_calls = 0

        # Provide minimal stubs for theme helper methods
        win._load_pixmaps = lambda: None
        win._setup_palette = lambda: None
        win._setup_style = lambda: None
        win._load_themed_icons = lambda: None
        win._style_sidebar_footer_buttons = lambda: None
        win._apply_tab_styles = lambda _t: None
        win._reload_button_stylesheet = lambda: ""
        win._refresh_combobox_views = lambda: None
        win._update_pscam_status = lambda: None
        win._refresh_phone_cam_firewall_button = lambda: None
        win._update_ds4_ui_readout = lambda: None
        win._update_phone_ctrl_status = lambda: setattr(
            win, "_phone_ctrl_status_calls", win._phone_ctrl_status_calls + 1
        )
        win.setStyleSheet = lambda _s: None
        win.findChildren = lambda _cls: []
        win.update = lambda: None
        win.winId = lambda: 0

        for attr in (
            "pix_ps_act", "pix_ps_inact",
            "pix_web_act", "pix_web_inact",
            "pix_ds4_act", "pix_ds4_inact",
            "pix_phone_act", "pix_phone_inact",
        ):
            setattr(win, attr, None)

        with mock.patch("ui.gui_qt.apply_windows_titlebar_theme"):
            LegacySensorQtGUI._apply_theme(win, True)
            LegacySensorQtGUI._apply_theme(win, False)

        self.assertEqual(win.card_phone_ctrl.icons_updated, 2)
        self.assertEqual(win.card_phone_ctrl.theme_refreshed, 2)
        self.assertEqual(win._phone_ctrl_status_calls, 2)


if __name__ == "__main__":
    unittest.main()
