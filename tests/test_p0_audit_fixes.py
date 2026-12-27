"""
Regression & contract tests for P0 Audit Fixes:
  - PyInstaller spec hiddenimports 100% parity (no missing modules, no phantom modules)
  - Release workflow checks every assets/webapp/*.html, ruff, and build_dlls.py --check
  - DeviceController firewall checks do NOT start HTTPS servers on UI thread; cleanup stops PhoneWebAppServer
  - MediaPipePoseBackend._close_slot_detectors() waits for worker threads before closing C++ detectors
  - SkalitzTracker 1P Relay sample_bgr ring isolation (no Frame N overwriting Frame N-1)
  - AsyncBridgeImageWorker ref-counted display_mask pool & RenderPacket release
  - NaN/Inf landmark & bone estimator sanitization
  - PhoneWebAppServer HTTPS redirect, 429 rate-limit, distinct firewall rule name, is_client_connected
  - fetch_legacylab_resource URL-encoded traversal defense
  - Win32 64-bit ctypes argtypes/restype declarations in gesture_win32 & tracking_session
"""
import ast
import math
import os
import socket
import ssl
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _discover_local_modules(pkg_names=("skalitz", "pose_backends", "sensor", "ui")) -> set[str]:
    found: set[str] = set()
    for pkg in pkg_names:
        base = ROOT_DIR / pkg
        for py_file in base.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(ROOT_DIR).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if parts:
                found.add(".".join(parts))
    return found


def _extract_spec_hiddenimports() -> list[str]:
    spec_text = (ROOT_DIR / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
    tree = ast.parse(spec_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "hiddenimports":
            val = node.value
            if isinstance(val, ast.BinOp) and isinstance(val.left, ast.List):
                val = val.left
            if isinstance(val, ast.List):
                return [elt.value for elt in val.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
    return []


class TestP0AuditFixes(unittest.TestCase):
    def test_pyinstaller_spec_hiddenimports_complete_and_no_phantoms(self):
        hidden = _extract_spec_hiddenimports()
        self.assertTrue(len(hidden) > 30, "Failed to parse hiddenimports from spec")
        hidden_set = set(hidden)

        local_mods = _discover_local_modules()
        missing = sorted(local_mods - hidden_set)
        self.assertEqual(missing, [], f"Modules missing from legacy_pscam_sensor.spec hiddenimports: {missing}")

        local_prefixes = ("skalitz", "pose_backends", "sensor", "ui")
        phantoms = []
        for mod in hidden:
            if mod.split(".")[0] in local_prefixes and mod not in local_mods:
                phantoms.append(mod)
        self.assertEqual(phantoms, [], f"Phantom non-existent modules in spec hiddenimports: {phantoms}")

    def test_release_workflow_verifies_all_webapp_templates_and_checks(self):
        rel_text = (ROOT_DIR / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        for html in sorted((ROOT_DIR / "assets" / "webapp").glob("*.html")):
            expected = f"dist/LegacyPSCam/_internal/assets/webapp/{html.name}"
            self.assertIn(expected, rel_text, f"release.yml missing bundled check for {html.name}")
        self.assertIn("ruff check", rel_text)
        self.assertIn("python tools/build_dlls.py", rel_text)
        self.assertIn("build_lps_launcher.py --check", rel_text)

    def test_firewall_checks_do_not_start_phone_servers_and_cleanup_stops_webapp(self):
        import sensor.phone_camera as pcam_mod
        import sensor.phone_controller as pctrl_mod
        import webapp.server as pweb_mod
        from sensor.config_manager import ConfigManager
        from ui.controllers.device_controller import DeviceController

        # Ensure clean global state
        for mod, attr in (
            (pcam_mod, "_GLOBAL_PHONE_CAMERA_SERVER"),
            (pctrl_mod, "_GLOBAL_PHONE_CTRL_SERVER"),
            (pweb_mod, "_GLOBAL_PHONE_WEBAPP_SERVER"),
        ):
            srv = getattr(mod, attr, None)
            if srv is not None and srv.running:
                srv.stop()
            setattr(mod, attr, None)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_mgr = ConfigManager(config_path=Path(tmpdir) / "cfg.json")
            cfg_mgr.config["webapp_controller_enabled"] = False
            ctrl = DeviceController(config_manager=cfg_mgr)

            # Calling firewall status MUST NOT start PhoneCameraServer or PhoneControllerServer
            fw_cam = ctrl.get_phone_cam_firewall_status()
            self.assertIn("port", fw_cam)
            self.assertIsNone(pcam_mod._GLOBAL_PHONE_CAMERA_SERVER)

            fw_ctrl = ctrl.get_phone_ctrl_firewall_status()
            self.assertIn("port", fw_ctrl)
            self.assertIsNone(pctrl_mod._GLOBAL_PHONE_CTRL_SERVER)

            # Same when unified Phone WebApp mode is enabled
            cfg_mgr.config["webapp_controller_enabled"] = True
            fw_web = ctrl.get_phone_cam_firewall_status()
            self.assertEqual(fw_web["port"], 8445)
            self.assertIsNone(pweb_mod._GLOBAL_PHONE_WEBAPP_SERVER)

            # Starting PhoneWebAppServer and calling cleanup() MUST stop it cleanly
            srv = pweb_mod.get_phone_webapp_server(port=0)
            self.assertFalse(srv.is_client_connected)
            self.assertTrue(srv.start(bind_host="127.0.0.1"))
            try:
                self.assertTrue(srv.running)
                ctrl.cleanup()
                self.assertFalse(srv.running)
            finally:
                if srv.running:
                    srv.stop()
                pweb_mod._GLOBAL_PHONE_WEBAPP_SERVER = None

    def test_mediapipe_close_slot_detectors_waits_before_closing(self):
        from pose_backends.mediapipe.backend import MediaPipePoseBackend

        events = []

        class FakePool:
            def shutdown(self, wait=False, cancel_futures=False):
                events.append(("shutdown", wait, cancel_futures))

        class FakeDet:
            def close(self):
                events.append(("close",))

        be = MediaPipePoseBackend.__new__(MediaPipePoseBackend)
        be._slot_pool = FakePool()
        be._slot_detectors = [FakeDet(), FakeDet()]
        be._slot_last_ts = [10, 20]

        be._close_slot_detectors()
        self.assertEqual(events[0], ("shutdown", True, True))
        self.assertEqual(events[1:], [("close",), ("close",)])

    def test_relay_prepare_job_isolates_sample_bgr_between_frames(self):
        from skalitz.engine.tracker import SkalitzTracker

        class FakeRelayBackend:
            def submit_video_relay(self, rgb, ts_ms):
                f = MagicMock()
                f.done.return_value = False
                return f

        tr = SkalitzTracker(backend=FakeRelayBackend(), cfg={"infer_quality_mode": "low"})
        # 1280x800 triggers downscaling into self._infer_bgr when roi_box is None
        frame1 = np.full((800, 1280, 3), 25, dtype=np.uint8)
        frame2 = np.full((800, 1280, 3), 210, dtype=np.uint8)

        job1 = tr.prepare_relay_job(frame1)
        self.assertIsNotNone(job1)
        mean1_before = float(job1.sample_bgr.mean())

        job2 = tr.prepare_relay_job(frame2)
        self.assertIsNotNone(job2)
        mean1_after = float(job1.sample_bgr.mean())
        mean2 = float(job2.sample_bgr.mean())

        self.assertAlmostEqual(mean1_before, mean1_after, delta=0.5)
        self.assertGreater(abs(mean2 - mean1_after), 100.0)
        self.assertIsNot(job1.sample_bgr, job2.sample_bgr)

    def test_async_image_worker_mask_pool_pins_retained_buffer(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker

        class DummyBridge:
            def write_image_only(self, *args, **kwargs):
                pass

        worker = AsyncBridgeImageWorker(DummyBridge())
        worker.start()
        try:
            def _make_job(slot_idx: int):
                pf = SimpleNamespace(slot_index=slot_idx, tracked=True, center_z=2.0, body_mask=None)

                class FakeSlot:
                    def execute_mask_job(self, pf_arg, args):
                        pf_arg.body_mask = np.full((240, 320), 255, dtype=np.uint8)
                        return pf_arg.body_mask

                return [(FakeSlot(), pf, (slot_idx,))]

            worker.submit(None, None, tracked=True, tracked_mask=1, skip_bgra=True, mask_jobs=_make_job(0))
            deadline = time.perf_counter() + 2.0
            retained = None
            while time.perf_counter() < deadline:
                retained = worker.retain_latest_display_mask()
                if retained is not None:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(retained)
            self.assertEqual(int(retained.array[0, 0]), 1)

            # Submit multiple new masks (slot 1 -> pixel index 2) while `retained` (slot 0 -> index 1) is still held
            for s_idx in (1, 1, 1, 1, 1):
                prev_writes = worker.writes_completed
                worker.submit(None, None, tracked=True, tracked_mask=2, skip_bgra=True, mask_jobs=_make_job(s_idx))
                t_end = time.perf_counter() + 1.5
                while worker.writes_completed == prev_writes and time.perf_counter() < t_end:
                    time.sleep(0.005)

            # Retained mask buffer MUST NOT have been overwritten while pinned!
            self.assertEqual(int(retained.array[0, 0]), 1)
            latest = worker.get_latest_display_mask()
            self.assertIsNotNone(latest)
            self.assertEqual(int(latest[0, 0]), 2)
            retained.release()
        finally:
            worker.stop()

    def test_nan_landmarks_and_bone_length_are_sanitized(self):
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.kinematics.body_cache import _RunningBoneEstimator

        est = _RunningBoneEstimator(lo=0.1, hi=1.0)
        est.observe(0.35)
        est.observe(float("nan"))
        est.observe(float("inf"))
        self.assertTrue(est.value is not None and math.isfinite(est.value))
        self.assertAlmostEqual(est.value, 0.35, places=4)

        slot = PlayerSlotState(slot_index=0, cfg={})
        world_lm = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        norm_lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
        # Inject NaN into wrist landmark (index 16)
        world_lm[16] = SimpleNamespace(x=float("nan"), y=0.1, z=0.0, visibility=0.95, presence=0.95)
        norm_lm[16] = SimpleNamespace(x=float("nan"), y=0.5, z=0.0, visibility=0.95, presence=0.95)

        from skalitz.vision.body_mask import build_body_mask

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Must NOT raise ValueError from int(NaN * w)
        pf = slot.process_detection(
            world_lm=world_lm,
            norm_lm=norm_lm,
            seg_mask_obj=None,
            frame_bgr=frame,
            frame_left=None,
            stereo_engine=None,
            stereo_mode="off",
            extract_joints_2d_fn=lambda nl, fw, fh: [(0, 0, 0.0)] * 25,
            build_body_mask_fn=build_body_mask,
            dt_infer=1.0 / 60.0,
            w=640,
            h=480,
            enforce_single_person_gate=False,
            sample_bgr=frame,
            primary_eye="right",
        )
        if pf is not None and pf.kinect_joints is not None:
            for j in pf.kinect_joints:
                for val in j:
                    self.assertTrue(math.isfinite(val))

    def test_phone_webapp_security_firewall_and_traversal_guards(self):
        from webapp.legacylab_bridge import fetch_legacylab_resource
        from webapp.server import PhoneWebAppServer, _PHONE_WEBAPP_FIREWALL_RULE_NAME

        # Traversal defense (including URL-encoded %2e%2e and backslashes)
        for bad in ("/resources/../secret.txt", "/resources/%2e%2e/secret.txt", "/resources/a\\b", "/etc/passwd"):
            data, _ = fetch_legacylab_resource(bad, host="127.0.0.1", port=1)
            self.assertIsNone(data, f"Path should have been rejected: {bad}")

        # Distinct firewall rule name forwarded to PhoneCameraServer
        with patch("sensor.phone_camera.PhoneCameraServer.ensure_windows_firewall_rule", return_value=(True, "ok")) as m:
            ok, _ = PhoneWebAppServer.add_windows_firewall_rule(8445)
            self.assertTrue(ok)
            m.assert_called_once_with(8445, rule_name=_PHONE_WEBAPP_FIREWALL_RULE_NAME)

        # HTTPS redirect on cleartext HTTP + 429 rate-limit on brute-force auth failures
        srv = PhoneWebAppServer(port=0)
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
        try:
            # 1. Plain HTTP -> 302 redirect to https://
            with socket.create_connection(("127.0.0.1", srv.actual_port), timeout=3.0) as s:
                s.sendall(b"GET /?t=abc HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                resp = s.recv(1024).decode("ascii", errors="ignore")
            self.assertIn("302 Found", resp)
            self.assertIn("Location: https://", resp)

            # 2. 10 invalid tokens -> 11th returns 429 Too Many Requests
            ctx = ssl._create_unverified_context()
            bad_url = f"https://127.0.0.1:{srv.actual_port}/?t=wrong"
            codes = []
            for _ in range(11):
                try:
                    with urllib.request.urlopen(bad_url, timeout=3.0, context=ctx):
                        pass
                except urllib.error.HTTPError as exc:
                    codes.append(exc.code)
                    exc.close()
            self.assertEqual(codes[:10], [403] * 10)
            self.assertEqual(codes[10], 429)
        finally:
            srv.stop()

    def test_win32_ctypes_64bit_signatures_declared(self):
        if os.name != "nt":
            self.skipTest("Windows-only ctypes test")
        from sensor import gesture_win32, tracking_session

        u32 = gesture_win32._get_user32()
        k32 = gesture_win32._get_kernel32()
        self.assertIsNotNone(u32.GetForegroundWindow.restype)
        self.assertIsNotNone(k32.OpenProcess.restype)
        self.assertIsNotNone(k32.CreateToolhelp32Snapshot.restype)
        self.assertIsNotNone(k32.CloseHandle.argtypes)

        ts_u32 = tracking_session._get_user32()
        self.assertIsNotNone(ts_u32.SetWindowPos.argtypes)
        self.assertEqual(len(ts_u32.SetWindowPos.argtypes), 7)

    def test_zero_cameras_does_not_spawn_powershell_and_hidden_kwargs(self):
        import subprocess
        from unittest import mock
        from sensor.camera_manager import CameraManager
        from sensor.camera_win32 import hidden_subprocess_kwargs

        if os.name == "nt":
            kw = hidden_subprocess_kwargs()
            self.assertEqual(kw.get("creationflags"), subprocess.CREATE_NO_WINDOW)
            si = kw.get("startupinfo")
            self.assertIsNotNone(si)
            self.assertTrue(bool(si.dwFlags & subprocess.STARTF_USESHOWWINDOW))
            self.assertEqual(si.wShowWindow, 0)

        with mock.patch("sensor.camera_manager.get_windows_camera_names_win32", return_value=[]), \
             mock.patch("sensor.camera_manager.subprocess.run") as m_run:
            names = CameraManager.get_windows_camera_names()
            if os.name == "nt":
                self.assertEqual(names, [])
                m_run.assert_not_called()

    def test_ps4_driver_install_info_and_settings_page_card(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller
        from PySide6.QtWidgets import QApplication
        from ui.pages.settings_page import SettingsPage

        info = PS4DriverInstaller.get_driver_install_info(use_cache=True)
        for k in ("installed", "is_own", "winusb_active", "driver_path", "firmware_path", "firmware_present", "status_label"):
            self.assertIn(k, info)

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        page = SettingsPage()
        try:
            page.set_ps4_driver_info({
                "installed": True,
                "is_own": True,
                "winusb_active": False,
                "driver_path": r"C:\Windows\System32\DriverStore\FileRepository\legacy_pscam_device.inf_amd64_test",
                "firmware_path": r"C:\ProgramData\LegacySensor\Firmware\firmware.bin",
                "firmware_present": True,
                "status_label": "Installed (Legacy PSCam WinUSB)",
            })
            self.assertIn("legacy_pscam_device.inf_amd64_test", page.lbl_ps4_driver_path.text())
            self.assertTrue(page.btn_ps4_open_folder.isEnabled())
            self.assertTrue(page.btn_ps4_uninstall.isEnabled())
            self.assertEqual(page.btn_ps4_repair.text(), "Repair")

            page.set_ps4_driver_info({
                "installed": False,
                "is_own": False,
                "winusb_active": False,
                "driver_path": "",
                "firmware_path": "",
                "firmware_present": False,
                "status_label": "Not installed",
            })
            self.assertFalse(page.btn_ps4_open_folder.isEnabled())
            self.assertFalse(page.btn_ps4_uninstall.isEnabled())
            self.assertEqual(page.btn_ps4_repair.text(), "Install")
        finally:
            page.deleteLater()


if __name__ == "__main__":
    unittest.main()
