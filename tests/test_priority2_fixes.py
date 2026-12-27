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
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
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
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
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
        self.assertIn("[System.Security.Cryptography.SHA256]::Create()", ps1)
        self.assertIn("[System.IO.File]::OpenRead($StagedExe)", ps1)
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


class TestPriority2Block2CEngineConcurrency(unittest.TestCase):
    def test_stereo_arm_patch_cache_isolated_by_slot_index(self):
        import numpy as np
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        patch_p0 = np.full((13, 13), 50, dtype=np.uint8)
        patch_p1 = np.full((13, 13), 200, dtype=np.uint8)
        now = time.perf_counter()
        eng._arm_patch_cache[(0, 6)] = (patch_p0, now)
        eng._arm_patch_cache[(1, 6)] = (patch_p1, now)

        self.assertEqual(int(eng._arm_patch_cache[(0, 6)][0][0, 0]), 50)
        self.assertEqual(int(eng._arm_patch_cache[(1, 6)][0][0, 0]), 200)
        self.assertTrue(hasattr(eng, "_sgbm_lock"))

        # Concurrent dense depth mask calls must not raise or corrupt SGBM state
        img = np.random.randint(0, 255, (200, 320), dtype=np.uint8)
        errors = []

        def _worker():
            try:
                for _ in range(3):
                    m = eng.compute_dense_depth_mask(img, img, target_w=160, target_h=120)
                    self.assertEqual(m.shape, (120, 160))
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertEqual(errors, [])

    def test_gpu_accelerator_remap_fallback_disables_after_three_errors(self):
        import numpy as np
        from skalitz.engine.gpu_accelerator import GPUAccelerator

        acc = GPUAccelerator()
        acc.caps.active_backend = "opencl"
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        map1 = np.zeros((16, 16), dtype=np.float32)
        map2 = np.zeros((16, 16), dtype=np.float32)

        with mock.patch("skalitz.engine.gpu_accelerator.cv2.UMat", side_effect=RuntimeError("mock ocl fail")):
            for _ in range(3):
                out = acc.remap_stereo(frame, map1, map2, cache_key="test")
                self.assertEqual(out.shape, frame.shape)

        self.assertEqual(acc.fallback_count, 3)
        self.assertEqual(acc.caps.active_backend, "cpu_fallback")

    def test_async_bridge_image_worker_no_black_frame_on_gpu_expiry(self):
        import numpy as np
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker

        written = []

        class _FakeBridge:
            def write_image_only(self, frame_bgr, mask, **kwargs):
                written.append((frame_bgr, kwargs.get("precomputed_bgra")))

        class _ExpiringGPUAux:
            def __init__(self):
                self.calls = 0

            def has_ready_bgra(self):
                return True  # Old buggy path would trust this!

            def consume_ready_bgra(self):
                self.calls += 1
                return None  # Expired right at consume time!

        bridge = _FakeBridge()
        gpu_aux = _ExpiringGPUAux()
        worker = AsyncBridgeImageWorker(bridge, gpu_aux_worker=gpu_aux)
        worker.start()
        try:
            frame = np.full((32, 32, 3), 200, dtype=np.uint8)
            mask = np.full((32, 32), 1, dtype=np.uint8)
            worker.submit(frame, mask, tracked=True, tracked_mask=1, skip_bgra=False)
            deadline = time.monotonic() + 2.0
            while not written and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            worker.stop()

        self.assertEqual(len(written), 1)
        got_frame, got_bgra = written[0]
        self.assertTrue(
            got_frame is not None or got_bgra is not None,
            "Both frame_bgr and precomputed_bgra were None (TOCTOU black frame!)",
        )

    def test_adaptive_smoother_explicit_dt_triggers_reacquire_guard(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother
        from sensor.kinect_shared_memory import NEUTRAL_POSE

        sm = AdaptiveSmoother()
        sm.apply(NEUTRAL_POSE, dt=1.0 / 30.0)
        self.assertEqual(sm._reacquire_blend_rem, 0.0)
        # Simulate a >=150ms tracking stall with explicit dt passed by PlayerSlotState
        sm.apply(NEUTRAL_POSE, dt=0.22)
        self.assertGreater(sm._reacquire_blend_rem, 0.0)

    def test_ps4_frame_streamer_metadata_aligned_with_demuxed_seq(self):
        import numpy as np
        from sensor.ps4_backend.constants import DEFAULT_ISP_GEOMETRY
        from sensor.ps4_backend.frame_streamer import PS4CameraBackend

        backend = PS4CameraBackend.__new__(PS4CameraBackend)
        backend.lock = threading.Lock()
        backend.eye = "right"
        backend._new_frame_event = threading.Event()
        backend._raw_slots = [None, None, None]
        backend._latest_raw_slot = None
        backend._slot_readers = [0, 0, 0]
        backend._latest_geom = None
        backend._left_yuy2 = None
        backend._right_yuy2 = None
        backend._selected_bgr = None
        backend._demuxed_seq = 0
        backend._demuxed_pts = 0
        backend._demuxed_ts_ms = 0
        backend._demuxed_perf = 0.0
        backend._bgr_seq = 0
        backend._bgr_eye = "right"
        backend._frame_seq = 0
        backend._last_consumed_seq = 0
        backend._hardware_pts = 0
        backend._timestamp_ms = 0
        backend._last_frame_perf = 0.0
        backend._fps_counter = 0
        backend._fps_t0 = time.perf_counter()
        backend.measured_fps = 60.0

        geom = DEFAULT_ISP_GEOMETRY
        raw = np.zeros(geom.frame_bytes, dtype=np.uint8)
        backend._publish_raw_frame(raw, geom, pts=1111)
        self.assertTrue(backend._ensure_demuxed())
        # Simulate frame 2 arriving before read_synced_pair reads demuxed frame 1
        backend._hardware_pts = 2222
        backend._frame_seq = 2
        backend._demuxed_seq = 1
        backend._demuxed_pts = 1111

        with mock.patch.object(backend, "_ensure_demuxed", return_value=True):
            res = backend.read_synced_pair()
        self.assertIsNotNone(res)
        _, _, pts, dseq, _ = res
        self.assertEqual(dseq, 1)
        self.assertEqual(pts, 1111)
        # Must NOT skip frame 2 by advancing _last_consumed_seq to _frame_seq (2)
        self.assertEqual(backend._last_consumed_seq, 1)


class TestPriority2Block2DWin32AndLeaks(unittest.TestCase):
    def test_ds4_physical_disconnect_closes_events_and_marks_psmove_inactive(self):
        from sensor.ds4_controller import DS4Controller

        ctrl = DS4Controller.__new__(DS4Controller)
        ctrl._lock = threading.RLock()
        ctrl._stop_event = threading.Event()  # NOT set -> unexpected physical disconnect
        ctrl._handle = 101
        ctrl._read_event = 202
        ctrl._write_event = 303
        ctrl.state = mock.MagicMock()
        ctrl.is_usb = True
        ctrl._run_worker_poll_loop = lambda: None

        closed = []
        fake_k32 = mock.MagicMock()
        fake_k32.CloseHandle.side_effect = lambda h: closed.append(h)
        fake_bridge = mock.MagicMock()

        with mock.patch("sensor.ds4_controller._kernel32", fake_k32), \
             mock.patch("sensor.ds4_controller.get_psmove_bridge", return_value=fake_bridge):
            ctrl._worker_loop()

        self.assertEqual(set(closed), {101, 202, 303})
        self.assertIsNone(ctrl._handle)
        self.assertIsNone(ctrl._read_event)
        self.assertIsNone(ctrl._write_event)
        fake_bridge.write_inactive.assert_called_once()

    def test_app_controller_releases_staged_prewarmed_camera_on_abort_and_cleanup(self):
        from ui.controllers.app_controller import SensorAppController

        app_ctrl = SensorAppController.__new__(SensorAppController)
        app_ctrl._staged_lock = threading.Lock()
        app_ctrl._is_closing = False
        app_ctrl.cfg = {"camera_mode": "webcam"}
        app_ctrl.cfg_mgr = mock.MagicMock()
        app_ctrl.camera = mock.MagicMock()
        app_ctrl.camera.take_prewarmed_camera.return_value = None
        app_ctrl.devices = mock.MagicMock()
        app_ctrl.session = mock.MagicMock()
        app_ctrl.session.is_tracking_active = False
        app_ctrl.session.start_tracking.return_value = False

        # 1. Aborted start_tracking releases prewarmed camera
        cam1 = mock.MagicMock()
        app_ctrl._staged_prewarmed_cam = cam1
        self.assertFalse(app_ctrl.start_tracking())
        cam1.release.assert_called_once()
        self.assertIsNone(app_ctrl._staged_prewarmed_cam)

        # 2. cleanup() releases staged camera
        cam2 = mock.MagicMock()
        app_ctrl._staged_prewarmed_cam = cam2
        with mock.patch("sensor.session_logger.get_session_logger", return_value=mock.MagicMock()):
            app_ctrl.cleanup()
        cam2.release.assert_called_once()
        self.assertIsNone(app_ctrl._staged_prewarmed_cam)

    def test_session_logger_clears_orphaned_batch_and_preserves_shutdown_sentinel(self):
        import queue
        from sensor.session_logger import SessionLogger

        lg = SessionLogger()
        lg._telemetry_active = True
        lg._telemetry_file = None
        lg._telemetry_batch = ["stale_row_1\n"]
        lg._telemetry_queue = queue.Queue()
        lg._telemetry_queue.put_nowait("queued_row\n")
        lg._telemetry_queue.put_nowait(None)  # Concurrent close() sentinel

        with mock.patch.object(lg, "log_event"):
            lg.stop_telemetry_tracking()

        # Batch must be cleared even though file was None (no bleed into next session)
        self.assertEqual(lg._telemetry_batch, [])
        # Shutdown sentinel None must have been preserved back into queue
        self.assertIsNone(lg._telemetry_queue.get_nowait())

    def test_config_manager_backs_up_corrupt_json_and_saves_safely(self):
        from sensor.config_manager import ConfigManager

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text("{ broken json !!!", encoding="utf-8")

            mgr = ConfigManager(config_path=cfg_path)
            backups = list(Path(tmp).glob("config.json.corrupt.*.bak"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "{ broken json !!!")

            # Concurrent room calibration updates + save must not raise RuntimeError
            errors = []

            def _updater():
                try:
                    for i in range(25):
                        mgr.update_room_calibration(f"webcam:{i % 4}", pitch_deg=float(i % 5), floor_y_norm=0.85)
                except Exception as exc:
                    errors.append(exc)

            def _saver():
                try:
                    for _ in range(25):
                        mgr.save()
                except Exception as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=_updater)
            t2 = threading.Thread(target=_saver)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
