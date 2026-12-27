"""
Regression tests for security hardening, cross-platform UI guards, lazy Play Space wizard,
refactored DS4/KinectEmulator helpers, and remaining technical-debt fixes:
  - POSIX 0o600 private key permissions in sensor/tls_manager.py
  - WebSocket Origin validation in sensor/lan_wss.py + PhoneCamera / PhoneController / PhoneWebApp
  - KinectEmulator staged proxy DLL SHA-256 re-verification before LoadLibraryW injection
  - macOS PlatformCapabilities UI guards (hide PS4 Camera, DS4, WinUSB driver card; mode fallback)
  - Lazy PlaySpaceWizardPage instantiation in ui/gui_qt.py
  - Refactored DS4Controller HID report layout parser & rumble transition logging
  - Thread-safe _ENERGY_CALIBRATION_LOCK in sensor/tracking_session.py
  - Accurate GPUAccelerator rejection status_reason when GPU is slower than CPU
  - macOS test kit monotonic capture_ts and Wine bridge feedback thread lifecycle cleanup
"""
from __future__ import annotations

import hashlib
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _recv_http_response(sock: socket.socket) -> bytes:
    sock.settimeout(2.0)
    chunks = []
    while True:
        try:
            data = sock.recv(4096)
        except socket.timeout:
            break
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


class TestTlsKeyPermissions(unittest.TestCase):
    def test_enforce_private_permissions_chmods_0o600_on_posix(self):
        from sensor import tls_manager as tm

        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "device_key.pem"
            key_path.write_text("PRIVATE KEY", encoding="utf-8")
            with mock.patch.object(tm.os, "name", "posix"), \
                    mock.patch.object(tm.os, "chmod") as m_chmod:
                tm._enforce_private_permissions(key_path)
            m_chmod.assert_called_once_with(key_path, 0o600)

    def test_atomic_write_text_private_uses_0o600_on_posix(self):
        from sensor import tls_manager as tm

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "service_key.pem"
            real_open = os.open
            opened_modes = []

            def _fake_open(path, flags, mode=0o777):
                opened_modes.append(mode)
                return real_open(path, flags, mode)

            with mock.patch.object(tm.os, "name", "posix"), \
                    mock.patch.object(tm.os, "open", side_effect=_fake_open), \
                    mock.patch.object(tm.os, "chmod") as m_chmod:
                tm._atomic_write_text(target, "SECRET-PEM", private=True)

            self.assertEqual(target.read_text(encoding="utf-8"), "SECRET-PEM")
            self.assertIn(0o600, opened_modes)
            self.assertTrue(any(call.args[1] == 0o600 for call in m_chmod.call_args_list))


class TestWebSocketOriginValidation(unittest.TestCase):
    def test_ws_origin_allowed_matrix(self):
        from sensor.lan_wss import ws_origin_allowed

        # Non-browser clients omit Origin -> allowed
        self.assertTrue(ws_origin_allowed(None, allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True))
        self.assertTrue(ws_origin_allowed("", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True))

        # Matching LAN IP, loopback, IPv6 loopback -> allowed
        self.assertTrue(
            ws_origin_allowed("https://192.168.1.50:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertTrue(
            ws_origin_allowed("https://localhost:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertTrue(
            ws_origin_allowed("https://127.0.0.1:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertTrue(
            ws_origin_allowed("https://[::1]:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )

        # Cross-site host, wrong port, downgraded scheme, invalid scheme -> rejected
        self.assertFalse(
            ws_origin_allowed("https://evil.example:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertFalse(
            ws_origin_allowed("https://192.168.1.50:9999", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertFalse(
            ws_origin_allowed("http://192.168.1.50:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=True)
        )
        self.assertTrue(
            ws_origin_allowed("http://192.168.1.50:8445", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=False)
        )
        self.assertFalse(
            ws_origin_allowed("file:///C:/evil.html", allowed_hosts=("192.168.1.50",), expected_port=8445, require_https=False)
        )

    def test_phone_camera_rejects_untrusted_ws_origin(self):
        from sensor.phone_camera import PhoneCameraServer

        srv = PhoneCameraServer()
        srv.running = True
        srv._ssl_ctx = None
        srv.actual_port = 8443
        srv.session_token = "tok-cam-1"

        client, server_sock = socket.socketpair()
        try:
            t = threading.Thread(target=srv._handle_connection, args=(server_sock, ("127.0.0.1", 55555)), daemon=True)
            t.start()
            req = (
                "GET /ws?token=tok-cam-1 HTTP/1.1\r\n"
                "Host: 127.0.0.1:8443\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Origin: https://evil.example:8443\r\n\r\n"
            ).encode("ascii")
            client.sendall(req)
            resp = _recv_http_response(client)
            t.join(timeout=2.0)
        finally:
            client.close()
            try:
                server_sock.close()
            except OSError:
                pass
        self.assertIn(b"403 Forbidden", resp)
        self.assertNotIn(b"101 Switching Protocols", resp)

    def test_phone_controller_rejects_untrusted_ws_origin(self):
        from sensor.phone_controller import PhoneControllerServer

        srv = PhoneControllerServer()
        srv.running = True
        srv._ssl_ctx = None
        srv.actual_port = 8444
        srv.session_token = "tok-ctrl-1"

        client, server_sock = socket.socketpair()
        try:
            t = threading.Thread(target=srv._handle_connection, args=(server_sock, ("127.0.0.1", 55556)), daemon=True)
            t.start()
            req = (
                "GET /ws?token=tok-ctrl-1 HTTP/1.1\r\n"
                "Host: 127.0.0.1:8444\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Origin: https://attacker.invalid:8444\r\n\r\n"
            ).encode("ascii")
            client.sendall(req)
            resp = _recv_http_response(client)
            t.join(timeout=2.0)
        finally:
            client.close()
            try:
                server_sock.close()
            except OSError:
                pass
        self.assertIn(b"403 Forbidden", resp)
        self.assertNotIn(b"101 Switching Protocols", resp)

    def test_webapp_server_rejects_untrusted_ws_origin(self):
        from webapp.server import PhoneWebAppServer

        srv = PhoneWebAppServer()
        srv.running = True
        srv._ssl_ctx = None
        srv.actual_port = 8445
        srv.session_token = "tok-web-1"

        client, server_sock = socket.socketpair()
        try:
            t = threading.Thread(target=srv._handle_connection, args=(server_sock, "127.0.0.1"), daemon=True)
            t.start()
            req = (
                "GET /ws?t=tok-web-1 HTTP/1.1\r\n"
                "Host: 127.0.0.1:8445\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Origin: https://evil.example:8445\r\n\r\n"
            ).encode("ascii")
            client.sendall(req)
            resp = _recv_http_response(client)
            t.join(timeout=2.0)
        finally:
            client.close()
            try:
                server_sock.close()
            except OSError:
                pass
        self.assertIn(b"403 Forbidden", resp)
        self.assertNotIn(b"101 Switching Protocols", resp)


class TestKinectEmulatorIntegrity(unittest.TestCase):
    def test_verify_staged_dll_integrity_detects_tampering(self):
        from sensor.kinect_emulator import KinectEmulatorDaemon

        daemon = KinectEmulatorDaemon()
        with tempfile.TemporaryDirectory() as td:
            dll = Path(td) / "Legacy20_test.dll"
            orig_bytes = b"MZ-TEST-PROXY-DLL-PAYLOAD"
            dll.write_bytes(orig_bytes)

            staged = daemon._stage_proxy_dll(dll, "Legacy20_test.dll")
            self.assertEqual(staged, dll)
            self.assertTrue(daemon._verify_staged_dll_integrity(dll, pid=1234, diag_key="test_ok"))

            # Tamper with bytes on disk after staging
            dll.write_bytes(orig_bytes + b"-TAMPERED")
            self.assertFalse(daemon._verify_staged_dll_integrity(dll, pid=1234, diag_key="test_tampered"))

            # _inject_remote_dll must abort before resolving LoadLibraryW or allocating remote memory
            with mock.patch.object(daemon, "_find_remote_export_64") as m_exp:
                base, finished = daemon._inject_remote_dll(
                    h_proc=0x1,
                    pid=1234,
                    exe_name="Legacy.exe",
                    k32_base=0x1000,
                    dll_path=dll,
                    dll_match=lambda n: n == "legacy20_test.dll",
                    is_64bit=True,
                    diag_suffix="_TEST",
                )
            self.assertIsNone(base)
            self.assertFalse(finished)
            m_exp.assert_not_called()
            self.assertEqual(daemon.last_error_code, "DLL_INTEGRITY_MISMATCH_TEST")
            self.assertIn((1234, "DLL_INTEGRITY_MISMATCH_TEST"), daemon._warned_pids)

            # Verify hash recorded matches original payload
            key = str(dll.resolve()).lower()
            self.assertEqual(daemon._staged_dll_hashes[key], hashlib.sha256(orig_bytes).hexdigest())


class TestMacOsUiCapabilitiesAndLazyWizard(unittest.TestCase):
    def test_macos_capabilities_hide_windows_hardware_and_fallback_mode(self):
        from PySide6.QtWidgets import QApplication
        from sensor import platform_support as ps
        from ui import LegacySensorGUI

        QApplication.instance() or QApplication([])
        mac_caps = ps.PlatformCapabilities(
            game_hook=False,
            named_shared_memory=False,
            ps4_camera=False,
            ds4_hid=False,
            framebus=False,
            gesture_input=False,
            webcam=True,
            phone=True,
            system_tray=True,
            opencv_window_thread=False,
        )

        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td) / "LegacyPSCam_Sensor"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "config.json").write_text('{"camera_mode": "pscam", "webapp_controller_enabled": true}', encoding="utf-8")

            with mock.patch.dict(os.environ, {"APPDATA": td}), \
                    mock.patch.object(ps, "CAPABILITIES", mac_caps):
                win = LegacySensorGUI(auto_discover=False)
                try:
                    # Saved pscam mode falls back to webcam on macOS
                    self.assertEqual(win.cfg["camera_mode"], "webcam")
                    # Windows-only sidebar cards and PS4 WinUSB driver card are hidden
                    self.assertTrue(win.card_pscam.isHidden())
                    self.assertTrue(win.card_ds4.isHidden())
                    self.assertTrue(win.settings_page.general_ps4_driver_card.isHidden())
                    # With WebApp enabled and DS4 hidden, no hand controller card is visible -> header hidden
                    self.assertTrue(win.lbl_controllers_hdr.isHidden())
                    self.assertTrue(win.sidebar_group_div.isHidden())

                    # Switching to legacy phone modes reveals Phone Controller + Hand Controllers header
                    win._apply_webapp_controller_sidebar_mode(False)
                    self.assertFalse(win.card_phone_ctrl.isHidden())
                    self.assertFalse(win.lbl_controllers_hdr.isHidden())
                    self.assertTrue(win.card_ds4.isHidden())
                    self.assertTrue(win.card_pscam.isHidden())

                    # Opening Settings does not launch PS4 driver probe on macOS
                    with mock.patch.object(win, "_refresh_ps4_driver_info_async") as m_probe:
                        win._open_settings_page("general")
                        m_probe.assert_not_called()
                finally:
                    win._quit_requested = True
                    win.controller.cleanup()
                    win.close()

    def test_lazy_play_space_wizard_is_none_until_requested(self):
        from PySide6.QtWidgets import QApplication
        from skalitz.kinematics import play_space_calibrator as psc
        from ui import LegacySensorGUI

        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"APPDATA": td, "LEGACYPSCAM_DEV_PLAY_SPACE": ""}), \
                mock.patch.object(psc, "PLAY_SPACE_CALIBRATION_ENABLED", False):
            win = LegacySensorGUI(auto_discover=False)
            try:
                self.assertIsNone(win.play_space_wizard)
                self.assertEqual(win.root_stack.count(), 2)
                # Theme refresh must handle None wizard cleanly
                win._apply_theme(True)
                win._apply_theme(False)
                self.assertIsNone(win.play_space_wizard)

                # Explicit lazy materialization adds wizard to root_stack
                wiz = win._ensure_play_space_wizard()
                self.assertIsNotNone(wiz)
                self.assertIs(win.play_space_wizard, wiz)
                self.assertEqual(win.root_stack.count(), 3)
            finally:
                win._quit_requested = True
                win.controller.cleanup()
                win.close()


class TestDS4RefactoredHelpers(unittest.TestCase):
    def test_parse_hid_report_layouts(self):
        from sensor.ds4_controller import DS4Controller

        # DS4 USB (0x01): D-pad UP (0) + Cross (0x20), R2 button (0x08), R2 analog 240, batt 80% charging
        usb = bytearray(64)
        usb[0] = 0x01
        usb[5] = 0x20  # dpad 0 (up) + cross
        usb[6] = 0x08 | 0x20  # r2 + options
        usb[7] = 0x01  # ps
        usb[9] = 240
        usb[30] = 0x10 | 8
        btns, trig, batt, chg, off = DS4Controller._parse_hid_report_layout(bytes(usb), is_dualsense=False)
        self.assertTrue(btns["cross"] and btns["dpad_up"] and btns["r2"] and btns["options"] and btns["ps"])
        self.assertEqual(trig, 240)
        self.assertEqual(batt, 80)
        self.assertTrue(chg)
        self.assertEqual(off, 13)

        # DS4 Extended BT (0x11)
        bt = bytearray(78)
        bt[0] = 0x11
        bt[7] = 0x48  # circle + neutral dpad (8)
        bt[8] = 0x04  # l2
        bt[11] = 128
        bt[32] = 5
        btns, trig, batt, chg, off = DS4Controller._parse_hid_report_layout(bytes(bt), is_dualsense=False)
        self.assertTrue(btns["circle"] and btns["l2"])
        self.assertFalse(btns["dpad_up"])
        self.assertEqual(trig, 128)
        self.assertEqual(batt, 50)
        self.assertFalse(chg)
        self.assertEqual(off, 15)

        # DualSense BT (0x31, >=55 bytes): base=2
        ds_bt = bytearray(78)
        ds_bt[0] = 0x31
        ds_bt[2 + 7] = 0x88  # triangle + neutral
        ds_bt[2 + 8] = 0x08  # r2
        ds_bt[2 + 5] = 250
        ds_bt[2 + 52] = 0x10 | 9
        btns, trig, batt, chg, off = DS4Controller._parse_hid_report_layout(bytes(ds_bt), is_dualsense=True)
        self.assertTrue(btns["triangle"] and btns["r2"])
        self.assertEqual(trig, 250)
        self.assertEqual(batt, 90)
        self.assertTrue(chg)
        self.assertEqual(off, 17)

    def test_log_rumble_transition_tracks_pulse_peak_and_duration(self):
        from sensor.ds4_controller import DS4Controller

        ctrl = DS4Controller()
        fb_state = {
            "prev_log_game_rumble": 0,
            "prev_log_ctrl_rumble": 0,
            "rumble_pulse_start_t": 0.0,
            "rumble_peak_game": 0,
            "rumble_peak_ctrl": 0,
        }
        events = []

        class _FakeLogger:
            def log_rumble_event(self, **kwargs):
                events.append(kwargs)

        with mock.patch("sensor.session_logger.get_session_logger", return_value=_FakeLogger()):
            ctrl._log_rumble_transition(10.0, 120, 120, 1, 1, fb_state)
            ctrl._log_rumble_transition(10.1, 255, 255, 2, 2, fb_state)
            ctrl._log_rumble_transition(10.25, 0, 0, 3, 3, fb_state)

        self.assertEqual(len(events), 3)
        self.assertAlmostEqual(events[-1]["duration_ms"], 250.0, places=3)
        self.assertEqual(events[-1]["peak_game"], 255)
        self.assertEqual(events[-1]["peak_ctrl"], 255)


class TestTrackingSessionEnergyLock(unittest.TestCase):
    def test_energy_calibration_status_is_lock_protected(self):
        from sensor import tracking_session as ts

        self.assertTrue(hasattr(ts, "_ENERGY_CALIBRATION_LOCK"))
        errors = []

        def _writer():
            try:
                for i in range(200):
                    with ts._ENERGY_CALIBRATION_LOCK:
                        ts._ENERGY_CALIBRATION_STATUS.clear()
                        ts._ENERGY_CALIBRATION_STATUS.update(active=True, windows=i, ready=(i % 2 == 0))
            except Exception as exc:
                errors.append(exc)

        def _reader():
            try:
                for _ in range(200):
                    snap = ts.get_energy_calibration_status()
                    self.assertIsInstance(snap, dict)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_writer), threading.Thread(target=_reader), threading.Thread(target=_reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        with ts._ENERGY_CALIBRATION_LOCK:
            ts._ENERGY_CALIBRATION_STATUS.clear()
        self.assertEqual(errors, [])


class TestGpuAcceleratorRejectionReason(unittest.TestCase):
    def test_slower_than_cpu_reason_is_not_misreported_as_budget_exceeded(self):
        from skalitz.engine.gpu_accelerator import GPUAccelerator

        acc = GPUAccelerator()
        acc._probed = True
        acc.caps.opencl_available = True
        acc.caps.device_type = "iGPU"
        acc.caps.bench_ran = True
        acc.caps.bench_cpu_ms = 0.80
        acc.caps.bench_gpu_ms = 1.17
        acc.caps.bench_speedup = 0.68  # below AUX_MIN_SPEEDUP (1.0), but <= AUX_MAX_GPU_MS_IGPU (6.0)

        with mock.patch("skalitz.engine.gpu_accelerator.cv2.ocl.setUseOpenCL"):
            caps = acc.configure(True, run_benchmark=False)
        self.assertEqual(caps.active_backend, "cpu_fallback")
        self.assertIn("slower than CPU", caps.status_reason)
        self.assertNotIn("exceeded safe aux budget", caps.status_reason)

        # Exceeding max_aux_ms (with speedup below SPEEDUP_THRESHOLD=1.02) still reports the budget reason
        acc.caps.bench_gpu_ms = 9.50
        acc.caps.bench_speedup = 1.01
        with mock.patch("skalitz.engine.gpu_accelerator.cv2.ocl.setUseOpenCL"):
            caps = acc.configure(True, run_benchmark=False)
        self.assertEqual(caps.active_backend, "cpu_fallback")
        self.assertIn("exceeded safe aux budget", caps.status_reason)


class TestMacOsKitFixes(unittest.TestCase):
    def test_webcam_tracker_uses_monotonic_perf_counter_for_capture_ts(self):
        src = (ROOT_DIR / "tools" / "macos_test_kit" / "mac" / "webcam_tracker.py").read_text(encoding="utf-8")
        self.assertNotIn("capture_ts=time.time()", src)
        self.assertIn("capture_ts=t_inf", src)

    def test_wine_bridge_stops_feedback_thread_on_disconnect(self):
        src = (ROOT_DIR / "tools" / "macos_test_kit" / "wine" / "lpsc_wine_bridge.py").read_text(encoding="utf-8")
        self.assertIn("stop_ev = threading.Event()", src)
        self.assertIn("while not stop_ev.is_set():", src)
        self.assertIn("stop_ev.wait(0.005)", src)
        self.assertIn("stop_ev.set()", src)
        self.assertIn("fb_thread.join(timeout=0.2)", src)


if __name__ == "__main__":
    unittest.main()
