"""
Regression tests for Critical Audit Fixes (Items 1 & 2):
  1. webapp/server.py: Open Redirect / Host Header Injection guard, bounded `_auth_fail_log` pruning,
     and `_conn_sem` release on `Thread.start()` failure.
  2. sensor/ps4_backend/firmware_manager.py & driver_installer.py: `find_local_firmware()`,
     `get_driver_install_info()` reporting real firmware presence, and UTF-8 BOM on generated `.ps1`.
  3. skalitz/engine/tracker.py & player_slot.py: monotonic `stereo_frame_token` replacing `id()` reuse.
  4. skalitz/kinematics/arm_guards.py: Kinect v2 `SPINE_SHOULDER` (20) instead of legacy `out[2]`
     and safe bounds checks for short joint sequences.
  5. Open-source `LPSSkalitz.exe` launcher, dead asset removal (`assets/webapp_icons/`, `DMSans.ttf`),
     splash generation with `InterTight`, and `auto_check_updates` opt-out.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class TestWebAppServerHardening(unittest.TestCase):
    def test_cleartext_redirect_never_reflects_untrusted_host_or_protocol_relative_path(self):
        from webapp.server import PhoneWebAppServer

        srv = PhoneWebAppServer(port=0)
        srv.actual_port = 8445
        srv._ssl_ctx = mock.MagicMock()

        # 1. Host Header Injection attempt on normal path
        c1, c2 = socket.socketpair()
        try:
            c1.sendall(b"GET /?t=abc HTTP/1.1\r\nHost: evil.example:9999\r\n\r\n")
            srv._handle_connection(c2, "192.168.1.99")
            resp = c1.recv(4096).decode("latin-1", errors="replace")
            self.assertIn("302 Found", resp)
            self.assertIn("Cache-Control: no-store", resp)
            self.assertIn(f"Location: https://{srv.get_active_ip()}:8445/?t=abc", resp)
            self.assertNotIn("evil.example", resp)
        finally:
            c1.close()
            c2.close()

        # 2. Protocol-relative Open Redirect path (//evil.example/pwn)
        c3, c4 = socket.socketpair()
        try:
            c3.sendall(b"GET //evil.example/pwn?t=abc HTTP/1.1\r\nHost: evil.example\r\n\r\n")
            srv._handle_connection(c4, "192.168.1.99")
            resp2 = c3.recv(4096).decode("latin-1", errors="replace")
            self.assertIn("302 Found", resp2)
            self.assertIn(f"Location: https://{srv.get_active_ip()}:8445/\r\n", resp2)
            self.assertNotIn("evil.example", resp2)
        finally:
            c3.close()
            c4.close()

    def test_auth_fail_log_prunes_expired_and_caps_at_256(self):
        from webapp.server import PhoneWebAppServer

        srv = PhoneWebAppServer(port=0)
        for i in range(300):
            srv._record_auth_failure(f"10.0.{i // 256}.{i % 256}")
        self.assertLessEqual(len(srv._auth_fail_log), 257)

        # Stale entry (> 60s old) is pruned on rate-limit check
        srv._auth_fail_log["192.0.2.99"] = [time.monotonic() - 120.0]
        self.assertFalse(srv._is_auth_rate_limited("192.0.2.99"))
        self.assertNotIn("192.0.2.99", srv._auth_fail_log)

    def test_accept_loop_releases_semaphore_if_thread_start_fails(self):
        from webapp.server import PhoneWebAppServer

        srv = PhoneWebAppServer(port=0)
        srv.running = True
        fake_conn = mock.MagicMock()

        class _FakeSrv:
            def __init__(self):
                self.calls = 0

            def accept(self):
                self.calls += 1
                if self.calls == 1:
                    return fake_conn, ("127.0.0.1", 55555)
                srv.running = False
                raise OSError("closed")

        srv._server_sock = _FakeSrv()
        initial_sem = srv._conn_sem._value
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread limit")):
            srv._accept_loop()

        fake_conn.close.assert_called_once()
        self.assertEqual(srv._conn_sem._value, initial_sem)


class TestPS4FirmwareAndDriverInstallerFixes(unittest.TestCase):
    def test_find_local_firmware_is_readonly_and_used_by_driver_install_info(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller
        from sensor.ps4_backend.firmware_manager import PS4FirmwareManager

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fallback_dir = td_path / "fallback"
            primary_dir = td_path / "primary"
            fallback_dir.mkdir()
            fw_file = fallback_dir / "firmware.bin"
            fw_file.write_bytes(b"VALID_FW_PAYLOAD")
            primary_fw = primary_dir / "firmware.bin"

            with (
                mock.patch.object(PS4FirmwareManager, "get_candidate_directories", return_value=[primary_dir, fallback_dir]),
                mock.patch.object(PS4FirmwareManager, "get_primary_firmware_path", return_value=primary_fw),
                mock.patch.object(PS4FirmwareManager, "validate_firmware_bytes", side_effect=lambda b: b == b"VALID_FW_PAYLOAD"),
            ):
                found = PS4FirmwareManager.find_local_firmware()
                self.assertEqual(found, fw_file)
                self.assertFalse(primary_fw.exists(), "find_local_firmware must not copy files onto disk")

                info = PS4DriverInstaller.get_driver_install_info(use_cache=True)
                self.assertTrue(info["firmware_present"])
                self.assertEqual(info["firmware_path"], str(fw_file))

            # Missing / corrupt firmware returns None and firmware_present=False
            fw_file.write_bytes(b"CORRUPT")
            with (
                mock.patch.object(PS4FirmwareManager, "get_candidate_directories", return_value=[primary_dir, fallback_dir]),
                mock.patch.object(PS4FirmwareManager, "get_primary_firmware_path", return_value=primary_fw),
                mock.patch.object(PS4FirmwareManager, "validate_firmware_bytes", return_value=False),
            ):
                self.assertIsNone(PS4FirmwareManager.find_local_firmware())
                info_missing = PS4DriverInstaller.get_driver_install_info(use_cache=True)
                self.assertFalse(info_missing["firmware_present"])
                self.assertEqual(info_missing["firmware_path"], str(primary_fw))

    def test_generated_powershell_scripts_include_utf8_bom(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        if os.name != "nt":
            self.skipTest("Windows-only elevated PowerShell script writer")

        captured_install_bytes: list[bytes] = []
        captured_rmcert_bytes: list[bytes] = []
        created_dirs: list[Path] = []
        orig_mkdtemp = tempfile.mkdtemp

        def _capture_mkdtemp(*args, **kwargs):
            d = orig_mkdtemp(*args, **kwargs)
            created_dirs.append(Path(d))
            return d

        fake_shell32 = mock.MagicMock()
        fake_shell32.ShellExecuteExW.return_value = 0

        try:
            with (
                tempfile.TemporaryDirectory() as inf_td,
                mock.patch("tempfile.mkdtemp", side_effect=_capture_mkdtemp),
                mock.patch("shutil.rmtree"),
                mock.patch("ctypes.WinDLL", return_value=fake_shell32),
                mock.patch("ctypes.get_last_error", return_value=1223),
            ):
                fake_inf = Path(inf_td) / "legacy_pscam_device.inf"
                fake_inf.write_text("[Version]\nProvider=Legacy\n", encoding="utf-8")
                PS4DriverInstaller._run_signed_catalog_install_elevated(fake_inf)
                PS4DriverInstaller._remove_local_driver_certificates()

            for d in created_dirs:
                for p in d.glob("install_winusb.ps1"):
                    captured_install_bytes.append(p.read_bytes())
                for p in d.glob("rmcert_*.ps1"):
                    captured_rmcert_bytes.append(p.read_bytes())
        finally:
            for d in created_dirs:
                shutil.rmtree(d, ignore_errors=True)

        self.assertTrue(captured_install_bytes, "Expected install_winusb.ps1 to be written")
        self.assertTrue(captured_install_bytes[0].startswith(b"\xef\xbb\xbf"), "install_winusb.ps1 must have UTF-8 BOM")
        self.assertTrue(captured_rmcert_bytes, "Expected rmcert_*.ps1 to be written")
        self.assertTrue(captured_rmcert_bytes[0].startswith(b"\xef\xbb\xbf"), "rmcert_*.ps1 must have UTF-8 BOM")


class TestStereoFrameTokenAndArmGuards(unittest.TestCase):
    def test_tracker_stereo_frame_token_is_monotonic_and_shared_between_2p_slots(self):
        from skalitz.engine.tracker import SkalitzTracker

        class _StubCalibrator:
            def rectify(self, a, b):
                return (a, b)

        class _StubStereoEngine:
            def __init__(self):
                self.calibrator = _StubCalibrator()
                self.seen_tokens = []

            def triangulate_sparse_joints(self, *args, **kwargs):
                return {}

            def compute_confirmed_background_mask_cached(self, *args, **kwargs):
                self.seen_tokens.append(kwargs.get("frame_token"))
                return None

        class _StubBackend:
            name = "stub"

            def detect_video(self, rgb, ts_ms):
                return None

            def reconfigure(self, **kwargs):
                pass

            def close(self):
                pass

        tracker = SkalitzTracker(
            max_players=2,
            cfg={"max_players": 2, "stereo_mode": "sparse_metric", "segmentation_mode": "accurate"},
            backend=_StubBackend(),
        )
        stub_stereo = _StubStereoEngine()
        tracker.stereo_engine = stub_stereo

        def _make_fake_det(cx: float):
            lm_norm = [types.SimpleNamespace(x=cx, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
            lm_norm[11] = types.SimpleNamespace(x=cx - 0.06, y=0.35, z=0.0, visibility=0.95, presence=0.95)
            lm_norm[12] = types.SimpleNamespace(x=cx + 0.06, y=0.35, z=0.0, visibility=0.95, presence=0.95)
            lm_norm[23] = types.SimpleNamespace(x=cx - 0.04, y=0.60, z=0.0, visibility=0.95, presence=0.95)
            lm_norm[24] = types.SimpleNamespace(x=cx + 0.04, y=0.60, z=0.0, visibility=0.95, presence=0.95)
            lm_world = [types.SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
            return (lm_world, lm_norm, None)

        frame_bgr = np.zeros((400, 640, 3), dtype=np.uint8)
        frame_left = np.zeros((400, 640), dtype=np.uint8)
        direct_dets = {0: _make_fake_det(0.3), 1: _make_fake_det(0.7)}

        seen_calls = []

        def _fake_process_detection(*args, **kwargs):
            seen_calls.append(kwargs.get("stereo_frame_token"))
            return None

        with (
            mock.patch.object(tracker.slots[0], "process_detection", side_effect=_fake_process_detection),
            mock.patch.object(tracker.slots[1], "process_detection", side_effect=_fake_process_detection),
        ):
            for _ in range(2):
                tracker._finalize_detections(
                    result=None,
                    frame_bgr=frame_bgr,
                    frame_left=frame_left,
                    sample_bgr=frame_bgr,
                    primary_eye="right",
                    w=640,
                    h=400,
                    roi_box=None,
                    dt_infer=1.0 / 30.0,
                    now_perf=time.perf_counter(),
                    capture_ts=None,
                    t_infer_start=time.perf_counter(),
                    is_acquiring_empty_room=False,
                    direct_slot_dets=direct_dets,
                )

        # Frame 1 -> both P1 and P2 share token 1; Frame 2 -> both share token 2
        self.assertEqual(seen_calls, [1, 1, 2, 2])

    def test_arm_guards_use_spine_shoulder_20_and_handle_short_joint_lists(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother()
        short_joints = [(0.0, 1.0, 2.0, 0.95) for _ in range(15)]
        # Must not raise IndexError when len(joints) <= 20
        sm._update_torso_frame(short_joints, 1.0 / 30.0)
        self.assertEqual(len(sm._guard_rear_arm_occlusion(short_joints, 1.0 / 30.0)), 15)

        # Verify _guard_rear_arm_occlusion reads SpineShoulder (20), NOT Neck (2)
        def _pose(neck_pos, wrist_l_pos, wrist_l_conf):
            j = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
            j[0] = (0.0, 0.95, 2.0, 0.95)
            j[2] = neck_pos
            j[20] = (0.0, 1.45, 2.0, 0.95)  # SpineShoulder
            j[4] = (-0.20, 1.45, 2.0, 0.95)
            j[8] = (0.20, 1.45, 2.0, 0.95)
            j[5] = (-0.24, 1.20, 2.10, 0.92)
            j[6] = (*wrist_l_pos, wrist_l_conf)
            j[7] = (wrist_l_pos[0] + 0.03, wrist_l_pos[1] - 0.06, wrist_l_pos[2] + 0.02, wrist_l_conf)
            j[9] = (0.45, 1.35, 1.95, 0.95)
            j[10] = (0.68, 1.25, 1.90, 0.95)
            j[11] = (0.76, 1.22, 1.88, 0.95)
            return j

        sm2 = AdaptiveSmoother()
        dt = 1.0 / 30.0
        # Seed torso frame & clean arm pose with Neck perturbed far away at X=+10m
        for _ in range(3):
            p = _pose((10.0, 10.0, 10.0, 0.95), (-0.12, 1.05, 2.15), 0.92)
            sm2._update_torso_frame(p, dt)
            sm2._guard_rear_arm_occlusion(p, dt)

        # Mild rear occlusion (0.38 <= wr_conf < 0.45) relies specifically on `behind_torso_drop`
        # which computes `wr - sh_c`. If sh_c wrongly used out[2] (X=+10m), abs(wr_spine_loc[0]) >> 0.18
        # and behind_torso_drop would fail to trigger!
        p_occ = _pose((10.0, 10.0, 10.0, 0.95), (-0.04, 1.15, 2.08), 0.42)
        sm2._guard_rear_arm_occlusion(p_occ, dt)
        self.assertIn("left", sm2._rear_occ_anchor, "Rear occlusion must reference SpineShoulder(20), not Neck(2)")


class TestOpenSourceLauncherAssetsAndPrivacy(unittest.TestCase):
    def test_lpsskalitz_launcher_is_open_source_and_verified(self):
        spec = importlib.util.spec_from_file_location("build_lps_launcher", ROOT / "tools" / "build_lps_launcher.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        exe_path = ROOT / "LPSSkalitz.exe"
        src_path = ROOT / "tools" / "lpsskalitz_launcher.cs"
        self.assertTrue(exe_path.is_file())
        self.assertTrue(src_path.is_file())
        mod.verify_launcher_pe(exe_path)

        src = src_path.read_text(encoding="utf-8")
        self.assertIn('Path.Combine(baseDir, "main.py")', src)
        self.assertIn("WindowsApps", src)
        self.assertNotIn("Legacy Sensor Lite", src)

        spec_text = (ROOT / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertNotIn("LPSSkalitz", spec_text)
        from sensor.kinect_emulator import KinectEmulatorDaemon
        self.assertFalse(KinectEmulatorDaemon.is_target_process_name("LPSSkalitz.exe"))

    def test_dead_assets_removed_and_splash_generates_without_dmsans(self):
        self.assertFalse((ROOT / "assets" / "webapp_icons").exists())
        self.assertFalse((ROOT / "assets" / "fonts" / "DMSans.ttf").exists())

        spec = importlib.util.spec_from_file_location("generate_splash", ROOT / "tools" / "generate_splash.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "splash_test.png"
            mod.generate_splash(out_png)
            self.assertTrue(out_png.is_file())
            self.assertEqual(out_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_auto_check_updates_config_default_and_opt_out(self):
        from sensor.config_manager import ConfigManager, DEFAULT_CONFIG

        self.assertIn("auto_check_updates", DEFAULT_CONFIG)
        self.assertTrue(DEFAULT_CONFIG["auto_check_updates"])
        disk_cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.assertTrue(disk_cfg.get("auto_check_updates"))
        sanitized = ConfigManager._sanitize_loaded_config({"auto_check_updates": False})
        self.assertFalse(sanitized["auto_check_updates"])

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("auto_check_updates", readme)
        self.assertIn("api.github.com", readme)

        # Verify gui_qt respects `auto_check_updates: False` on startup
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI

        _app = QApplication.instance() or QApplication([])
        scheduled_callbacks = []

        def _fake_single_shot(ms, parent, cb):
            scheduled_callbacks.append((ms, getattr(cb, "__name__", str(cb))))

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            cfg_path.write_text(json.dumps({"auto_check_updates": False}), encoding="utf-8")
            with (
                mock.patch("sensor.config_manager.get_config_path", return_value=cfg_path),
                mock.patch.object(QTimer, "singleShot", side_effect=_fake_single_shot),
            ):
                gui = LegacySensorQtGUI(start_background_timers=True)
                try:
                    cb_names = [name for _, name in scheduled_callbacks]
                    self.assertNotIn("check_for_updates_async", cb_names)
                finally:
                    gui.close()
                    gui.deleteLater()


if __name__ == "__main__":
    unittest.main()
