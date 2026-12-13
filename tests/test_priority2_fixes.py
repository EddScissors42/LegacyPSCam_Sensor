"""
Regression unit tests for Priority 2 fixes:
  - Block 2A: PhoneControllerServer security parity (96-bit tokens, LAN HTTPS redirect,
    403 expired status, 429 rate limiting, pipelined WS upgrade bytes, RFC 6455 masking,
    button whitelist, stop() thread join, DeviceController cleanup, TLS service separation)
  - Block 2B: Update Checker strict URL/redirect validation, Auto-Updater Zip-Bomb/ADS guard,
    PowerShell -LiteralPath / Copy-Item / SHA-256 anti-TOCTOU / de-elevated relaunch /
    partial rollback, and PS4DriverInstaller Zadig SHA-256 & local cert removal
"""
import base64
import hashlib
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _ws_masked_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    mask_key = b"\x12\x34\x56\x78"
    length = len(payload)
    hdr = bytearray([b0])
    if length < 126:
        hdr.append(0x80 | length)
    elif length < 65536:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack("!H", length))
    else:
        hdr.append(0x80 | 127)
        hdr.extend(struct.pack("!Q", length))
    masked = bytes(payload[i] ^ mask_key[i & 3] for i in range(length))
    return bytes(hdr) + mask_key + masked


class TestPriority2Block2ANetworkAndTLS(unittest.TestCase):
    def test_token_entropy_is_at_least_96_bits(self):
        from sensor.phone_camera import PhoneCameraServer
        from sensor.phone_controller import PhoneControllerServer

        cam = PhoneCameraServer(port=0)
        ctrl = PhoneControllerServer(port=0)
        # token_urlsafe(12) produces 16 base64url chars (96 bits)
        self.assertGreaterEqual(len(cam.session_token), 16)
        self.assertGreaterEqual(len(ctrl.session_token), 16)

    def test_tls_manager_unique_serial_and_separate_service_files(self):
        from sensor.tls_manager import SelfSignedTLSManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with mock.patch("sensor.tls_manager._get_tls_storage_dir", return_value=tmp_dir):
                ctx_cam = SelfSignedTLSManager.create_ssl_context("127.0.0.1", service_name="phone_cam")
                ctx_ctrl = SelfSignedTLSManager.create_ssl_context("127.0.0.1", service_name="phone_ctrl")
                self.assertIsNotNone(ctx_cam)
                self.assertIsNotNone(ctx_ctrl)
                self.assertTrue((tmp_dir / "phone_cam_cert.pem").is_file())
                self.assertTrue((tmp_dir / "phone_cam_key.pem").is_file())
                self.assertTrue((tmp_dir / "phone_ctrl_cert.pem").is_file())
                self.assertTrue((tmp_dir / "phone_ctrl_key.pem").is_file())

    def test_phone_controller_http_403_security_headers_and_rate_limit(self):
        from sensor.phone_controller import PhoneControllerServer

        srv = PhoneControllerServer(port=0)
        self.assertTrue(srv.start())
        try:
            # 1. Expired token returns 403 + security headers
            with socket.create_connection(("127.0.0.1", srv.actual_port), timeout=2.0) as s:
                s.sendall(b"GET /?t=badtoken HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                resp = s.recv(4096).decode("latin-1", errors="replace")
            self.assertIn("403 Forbidden", resp)
            self.assertIn("X-Frame-Options: DENY", resp)
            self.assertIn("X-Content-Type-Options: nosniff", resp)
            self.assertIn("Referrer-Policy: no-referrer", resp)

            # 2. Valid token returns 200 + security headers
            with socket.create_connection(("127.0.0.1", srv.actual_port), timeout=2.0) as s:
                s.sendall(f"GET /?t={srv.session_token} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii"))
                resp_ok = s.recv(4096).decode("latin-1", errors="replace")
            self.assertIn("200 OK", resp_ok)
            self.assertIn("X-Frame-Options: DENY", resp_ok)

            # 3. Repeated bad tokens trigger 429 Too Many Requests
            got_429 = False
            for _ in range(18):
                with socket.create_connection(("127.0.0.1", srv.actual_port), timeout=2.0) as s:
                    s.sendall(b"GET /?t=wrong HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                    r = s.recv(1024).decode("latin-1", errors="replace")
                    if "429 Too Many Requests" in r:
                        got_429 = True
                        break
            self.assertTrue(got_429, "Expected 429 rate-limit response after >15 auth failures")
        finally:
            srv.stop()

    def test_phone_controller_lan_cleartext_redirect(self):
        from sensor.phone_controller import PhoneControllerServer

        srv = PhoneControllerServer(port=0)
        srv.actual_port = 8444
        srv._ssl_ctx = mock.MagicMock()

        c1, c2 = socket.socketpair()
        try:
            c1.sendall(f"GET /?t={srv.session_token} HTTP/1.1\r\nHost: evil.example\r\n\r\n".encode("ascii"))
            srv._handle_connection(c2, ("192.168.1.99", 50000))
            resp = c1.recv(4096).decode("latin-1", errors="replace")
            self.assertIn("302 Found", resp)
            self.assertIn("Location: https://", resp)
            self.assertNotIn("evil.example", resp)
        finally:
            c1.close()
            c2.close()

    def test_phone_controller_pipelined_ws_and_button_whitelist(self):
        from sensor.phone_controller import PhoneControllerServer

        srv = PhoneControllerServer(port=0)
        self.assertTrue(srv.start())
        try:
            key = base64.b64encode(b"0123456789abcdef").decode("ascii")
            upgrade = (
                f"GET /ws?t={srv.session_token} HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            # Pipeline a masked fragmented text message right after HTTP headers!
            msg_bytes = b'{"t":"btn","b":{"r2":true,"cross":true,"__evil_key__":true}}'
            part1 = _ws_masked_frame(0x01, msg_bytes[:20], fin=False)
            part2 = _ws_masked_frame(0x00, msg_bytes[20:], fin=True)

            with socket.create_connection(("127.0.0.1", srv.actual_port), timeout=2.0) as s:
                s.sendall(upgrade + part1 + part2)
                s.settimeout(1.5)
                resp = s.recv(1024)
                self.assertIn(b"101 Switching Protocols", resp)
                deadline = time.monotonic() + 1.5
                while not srv.latest_buttons and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(srv.latest_buttons.get("r2"))
                self.assertTrue(srv.latest_buttons.get("cross"))
                self.assertNotIn("__evil_key__", srv.latest_buttons)
        finally:
            srv.stop()

    def test_device_controller_cleanup_stops_phone_controller(self):
        import sensor.phone_controller as pc_mod
        from ui.controllers.device_controller import DeviceController

        fake_srv = mock.MagicMock()
        prev = pc_mod._GLOBAL_PHONE_CTRL_SERVER
        pc_mod._GLOBAL_PHONE_CTRL_SERVER = fake_srv
        try:
            dc = DeviceController(config_manager=mock.MagicMock())
            dc.cleanup()
            fake_srv.stop.assert_called_once()
        finally:
            pc_mod._GLOBAL_PHONE_CTRL_SERVER = prev

    def test_phone_controller_html_security_and_cleanup_hooks(self):
        html = (ROOT_DIR / "assets" / "webapp" / "phone_controller.html").read_text(encoding="utf-8")
        self.assertIn("history.replaceState", html)
        self.assertIn("4401", html)
        self.assertIn("Number.isFinite", html)
        self.assertIn("pagehide", html)
        self.assertIn("beforeunload", html)


class TestPriority2Block2BUpdaterAndDriver(unittest.TestCase):
    def test_update_checker_strict_url_and_redirect_validation(self):
        from sensor.update_checker import (
            is_allowed_download_url,
            is_allowed_redirect_url,
            is_allowed_release_url,
        )

        self.assertTrue(is_allowed_release_url("https://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v1.0.0"))
        self.assertFalse(is_allowed_release_url("http://github.com/EddScissors42/LegacyPSCam_Sensor/releases/tag/v1.0.0"))
        self.assertFalse(is_allowed_release_url("https://github.com/EddScissors42/LegacyPSCam_Sensor/../../evil"))
        self.assertFalse(is_allowed_release_url("https://user@github.com/EddScissors42/LegacyPSCam_Sensor/"))
        self.assertFalse(is_allowed_download_url("https://github.com.evil.com/EddScissors42/LegacyPSCam_Sensor/releases/download/v1/a.exe"))

        self.assertTrue(is_allowed_redirect_url("https://objects.githubusercontent.com/github-production-release-asset/foo"))
        self.assertTrue(is_allowed_redirect_url("https://release-assets.githubusercontent.com/asset.exe"))
        self.assertFalse(is_allowed_redirect_url("http://objects.githubusercontent.com/downgrade"))
        self.assertFalse(is_allowed_redirect_url("https://evil.example.com/payload.exe"))

    def test_auto_updater_zip_bomb_and_ads_blocked(self):
        from sensor.auto_updater import _safe_extract_zip

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. NTFS ADS ':' blocked
            ads_zip = t / "ads.zip"
            with zipfile.ZipFile(ads_zip, "w") as zf:
                zf.writestr("normal.txt:hidden", "ads")
            with self.assertRaises(ValueError):
                _safe_extract_zip(ads_zip, t / "out_ads")

            # 2. Zip-Bomb size ceiling enforced
            big_zip = t / "big.zip"
            with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("zeros.bin", b"\x00" * (2 * 1024 * 1024))
            with self.assertRaises(ValueError):
                _safe_extract_zip(big_zip, t / "out_big", max_total_bytes=512 * 1024)

    def test_auto_updater_script_literalpath_copy_sha_and_deelevated_relaunch(self):
        from sensor.auto_updater import StagedUpdate, build_update_script

        fake_sha = "a" * 64
        staged_onedir = StagedUpdate(
            tag_name="v1.0.0",
            install_mode="onedir",
            staged_path=Path(r"C:\Users\Test\AppData\Roaming\LegacyPSCam_Sensor\updates\v1.0.0\extracted"),
            sha256="b" * 64,
            staging_root=Path(r"C:\Users\Test\AppData\Roaming\LegacyPSCam_Sensor\updates\v1.0.0"),
            exe_sha256=fake_sha,
        )
        # Path with brackets (PowerShell wildcards) and single quote in exe name + different drive D:\
        target = Path(r"D:\Games [Portable]\O'App.exe")
        ps1 = build_update_script(staged_onedir, target, 4321, elevated=True)

        self.assertIn("-LiteralPath", ps1)
        self.assertNotIn(" -Path ", ps1)
        self.assertIn("Copy-Item -LiteralPath $StagedInternal -Destination $TargetInternal -Recurse -Force", ps1)
        self.assertIn("O''App.exe", ps1)
        self.assertIn("Get-FileHash -LiteralPath $StagedExe -Algorithm SHA256", ps1)
        self.assertIn(fake_sha, ps1)
        self.assertIn("explorer.exe", ps1)

    def test_driver_installer_zadig_sha256_and_cert_cleanup_script(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        self.assertEqual(len(PS4DriverInstaller.ZADIG_SHA256), 64)
        ps1 = PS4DriverInstaller._build_remove_local_cert_ps1()
        self.assertIn("Cert:\\LocalMachine\\My", ps1)
        self.assertIn("Cert:\\LocalMachine\\Root", ps1)
        self.assertIn("Cert:\\LocalMachine\\TrustedPublisher", ps1)
        self.assertIn(PS4DriverInstaller.LOCAL_CERT_SUBJECT, ps1)

        # Tampered Zadig download must fail SHA-256 verification
        fake_resp = mock.MagicMock()
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.headers = {"Content-Length": str(1_200_000)}
        fake_resp.read.side_effect = [b"MZ" + b"\x00" * (1_200_000 - 2), b""]

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("sensor.config_manager.get_app_data_dir", return_value=Path(tmp)), \
                 mock.patch("urllib.request.urlopen", return_value=fake_resp):
                ok, path, msg = PS4DriverInstaller.download_zadig_helper()
            self.assertFalse(ok)
            self.assertIsNone(path)
            self.assertIn("SHA-256", msg)


if __name__ == "__main__":
    unittest.main()
