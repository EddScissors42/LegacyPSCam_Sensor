"""
Contract & structural invariant tests for Priority 3:
  - config.json template parity with DEFAULT_CONFIG
  - CLI --mode choices parity (including phone_ctrl)
  - skalitz.kinematics.landmarks & arm_guards modular extraction & parity
  - KinectEmulatorDaemon unified PE32/PE32+ helpers
  - DeviceController Phone Controller MVP facade (QR PIL, IP list, status, cleanup)
  - ui.icons.get_dropdown_arrow_url dark-mode content-hash cache invalidation
  - legacy_pscam_sensor.spec hiddenimports parity
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._platform import windows_only

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestPriority3Contracts(unittest.TestCase):
    def test_config_json_template_matches_default_config_keys(self):
        from sensor.config_manager import DEFAULT_CONFIG

        template = json.loads((ROOT_DIR / "config.json").read_text(encoding="utf-8"))
        missing = [k for k in DEFAULT_CONFIG if k not in template]
        extra = [k for k in template if k not in DEFAULT_CONFIG]
        self.assertEqual(missing, [], f"config.json missing DEFAULT_CONFIG keys: {missing}")
        self.assertEqual(extra, [], f"config.json has unknown keys not in DEFAULT_CONFIG: {extra}")

    def test_cli_mode_choices_include_all_five_devices(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "main.py"), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for mode in ("pscam", "webcam", "phone_cam", "ds4", "phone_ctrl"):
            self.assertIn(mode, proc.stdout)

    def test_skalitz_landmarks_and_arm_guards_reexports_and_parity(self):
        from skalitz.kinematics import arm_guards, landmarks, pose_filters

        self.assertIs(pose_filters.NOSE, landmarks.NOSE)
        self.assertIs(pose_filters.RIGHT_FOOT_INDEX, landmarks.RIGHT_FOOT_INDEX)
        self.assertIs(pose_filters.KINECT_CONNECTIONS, landmarks.KINECT_CONNECTIONS)
        self.assertIs(pose_filters.EXTREMITY_JOINTS, landmarks.EXTREMITY_JOINTS)
        self.assertIs(pose_filters.avg, landmarks.avg)
        self.assertIs(pose_filters.lerp, landmarks.lerp)
        self.assertTrue(issubclass(pose_filters.AdaptiveSmoother, arm_guards._AdaptiveSmootherArmGuardsMixin))

        smoother = pose_filters.AdaptiveSmoother()
        base_joints = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
        base_joints[20] = (0.0, 1.45, 2.0, 0.95)
        base_joints[4] = (-0.20, 1.45, 2.0, 0.95)
        base_joints[8] = (0.20, 1.45, 2.0, 0.95)
        base_joints[5] = (-0.32, 1.20, 1.95, 0.95)
        base_joints[6] = (-0.38, 1.00, 1.90, 0.95)
        base_joints[7] = (-0.40, 0.92, 1.88, 0.95)
        base_joints[9] = (0.32, 1.20, 1.95, 0.95)
        base_joints[10] = (0.38, 1.00, 1.90, 0.95)
        base_joints[11] = (0.40, 0.92, 1.88, 0.95)

        out1 = smoother.apply(base_joints, dt=1.0 / 60.0)
        moved = list(base_joints)
        moved[6] = (-0.42, 1.05, 1.88, 0.95)
        out2 = smoother.apply(moved, dt=1.0 / 60.0)
        self.assertEqual(len(out1), 25)
        self.assertEqual(len(out2), 25)
        self.assertTrue(smoother._torso_frame_ready)

    @windows_only("Just Dance DLL injection (Win32 process APIs)")
    def test_kinect_emulator_unified_pe_helpers(self):
        import sensor.kinect_emulator as ke

        self.assertFalse(hasattr(ke, "KINECT_ORDINALS_ORDER"))
        daemon = ke.KinectEmulatorDaemon(cfg={})
        for attr in (
            "_read_remote_pe_header",
            "_find_remote_export_arch",
            "_get_dll_exports_arch",
            "_find_kinect_iat_descriptor_arch",
            "_find_kinect_delay_iat_descriptor_arch",
            "_resolve_iat_via_ilt_arch",
            "_read_remote_pe32_header",
            "_read_remote_pe64_header",
            "_find_remote_export",
            "_find_remote_export_64",
            "_get_dll_exports",
            "_get_dll_exports_64",
            "_find_kinect_iat_descriptor",
            "_find_kinect_iat_descriptor_64",
            "_find_kinect_delay_iat_descriptor",
            "_find_kinect_delay_iat_descriptor_64",
            "_resolve_iat_via_ilt",
            "_resolve_iat_via_ilt_64",
            "_validate_fallback_iat_rva",
        ):
            self.assertTrue(hasattr(daemon, attr), f"Missing expected emulator helper: {attr}")
        self.assertFalse(daemon._validate_fallback_iat_rva(None, 0, 0x1000, 32))

    def test_device_controller_phone_ctrl_mvp_facade(self):
        import sensor.phone_controller as pc_mod
        from sensor.config_manager import ConfigManager
        from ui.controllers.device_controller import DeviceController

        old_global = pc_mod._GLOBAL_PHONE_CTRL_SERVER
        if old_global is not None and old_global.running:
            old_global.stop()
        pc_mod._GLOBAL_PHONE_CTRL_SERVER = None

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_mgr = ConfigManager(config_path=Path(tmpdir) / "cfg.json")
            cfg_mgr.config["phone_ctrl_port"] = 0
            ctrl = DeviceController(config_manager=cfg_mgr)
            try:
                self.assertFalse(ctrl.is_phone_ctrl_server_running())
                srv = ctrl.ensure_phone_ctrl_server_started()
                self.assertTrue(srv.running)
                self.assertTrue(ctrl.is_phone_ctrl_server_running())

                ips, active_ip = ctrl.list_phone_ctrl_ips()
                self.assertIsInstance(ips, list)
                self.assertTrue(bool(active_ip))

                pil_qr, url = ctrl.render_phone_ctrl_qr_image(rotate_token=False)
                self.assertIsNotNone(pil_qr)
                self.assertTrue(url.startswith("https://"))
                self.assertEqual(pil_qr.size, (300, 300))

                st = ctrl.get_phone_ctrl_status()
                self.assertFalse(st["connected"])
                self.assertTrue(st["running"])

                ctrl.set_phone_ctrl_sensitivity(1.25)
                self.assertAlmostEqual(srv.sensitivity, 1.25)
                ctrl.set_phone_ctrl_sync_feedback(False)
                self.assertFalse(srv.sync_feedback)
            finally:
                ctrl.cleanup()
                self.assertFalse(ctrl.is_phone_ctrl_server_running())
                pc_mod._GLOBAL_PHONE_CTRL_SERVER = None

    def test_dropdown_arrow_url_dark_mode_uses_content_hash(self):
        from PIL import Image
        from ui.icons import get_dropdown_arrow_url

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "arrow1.png"
            p2 = Path(tmpdir) / "arrow2.png"
            Image.new("RGBA", (12, 12), (20, 30, 40, 255)).save(p1)
            Image.new("RGBA", (12, 12), (20, 30, 40, 128)).save(p2)

            url1 = get_dropdown_arrow_url(p1, dark_mode=True)
            url2 = get_dropdown_arrow_url(p2, dark_mode=True)
            self.assertRegex(url1, r"legacy_pscam_ui_arrow_down_dark_[0-9a-f]{8}\.png$")
            self.assertRegex(url2, r"legacy_pscam_ui_arrow_down_dark_[0-9a-f]{8}\.png$")
            self.assertNotEqual(url1, url2)

    def test_pyinstaller_spec_includes_new_skalitz_kinematics_modules(self):
        spec_text = (ROOT_DIR / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertIn("'skalitz.kinematics.landmarks'", spec_text)
        self.assertIn("'skalitz.kinematics.arm_guards'", spec_text)

    def test_phone_ctrl_start_button_visible_and_enabled_when_connected(self):
        import os
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from sensor.config_manager import ConfigManager
        from ui.controllers.app_controller import SensorAppController
        from ui.gui_qt import LegacySensorQtGUI

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_mgr = ConfigManager(config_path=Path(tmpdir) / "cfg.json")
            cfg_mgr.config["phone_cam_port"] = 0
            cfg_mgr.config["phone_ctrl_port"] = 0
            cfg_mgr.config["camera_mode"] = "phone_ctrl"
            ctrl = SensorAppController(cfg_mgr)
            gui = LegacySensorQtGUI(auto_discover=False, controller=ctrl)
            try:
                gui.cfg["camera_mode"] = "phone_ctrl"
                mock_status = {
                    "connected": True,
                    "sensors_active": True,
                    "running": True,
                    "streaming": False,
                    "device_name": "iPhone",
                    "client_ip": "192.168.1.50",
                    "hz": 60.0,
                    "battery": 85,
                    "is_charging": False,
                    "accel_g": (0.0, 1.0, 0.0),
                    "total_g": 1.0,
                    "buttons": [],
                    "rgb": (0, 67, 156),
                }
                with patch.object(gui.controller.devices, "get_phone_ctrl_status", return_value=mock_status):
                    self.assertTrue(gui.is_device_ready_for_tracking("phone_ctrl"))
                    gui._update_start_button_state()
                    self.assertFalse(gui.btn_start.isHidden())
                    self.assertTrue(gui.btn_start.isEnabled())
                    self.assertEqual(gui.btn_start.text(), "START PHONE CONTROLLER")
            finally:
                gui.close()

    def test_tls_manager_reuses_persisted_cert_and_includes_mdns_san(self):
        from unittest.mock import patch
        import sensor.tls_manager as tm
        from sensor.phone_camera import PhoneCameraServer

        with tempfile.TemporaryDirectory() as tmpdir:
            tls_dir = Path(tmpdir)
            with patch.object(tm, "_get_tls_storage_dir", return_value=tls_dir):
                tm.SelfSignedTLSManager.create_ssl_context(
                    "192.168.1.42", extra_ips=["192.168.1.42"], service_name="test_reuse"
                )
                cert_path = tls_dir / "test_reuse_cert.pem"
                first_pem = cert_path.read_text(encoding="ascii")

                # Second call with same IPs must reuse the exact same persisted cert (same serial)
                tm.SelfSignedTLSManager.create_ssl_context(
                    "192.168.1.42", extra_ips=["192.168.1.42"], service_name="test_reuse"
                )
                second_pem = cert_path.read_text(encoding="ascii")
                self.assertEqual(first_pem, second_pem)

                # Adding a new LAN IP must regenerate the certificate
                tm.SelfSignedTLSManager.create_ssl_context(
                    "192.168.1.42", extra_ips=["10.0.0.5"], service_name="test_reuse"
                )
                third_pem = cert_path.read_text(encoding="ascii")
                self.assertNotEqual(first_pem, third_pem)

        mdns_host = tm.SelfSignedTLSManager.get_local_mdns_hostname()
        if mdns_host:
            cert_pem, _ = tm.SelfSignedTLSManager.build_self_signed_pem("192.168.1.42")
            import base64
            der = base64.b64decode("".join(line for line in cert_pem.splitlines() if not line.startswith("---")))
            self.assertIn(mdns_host.encode("ascii"), der)
            # Dropdown must stay clean with real LAN IPs only (no extra .local option)
            lan_list = PhoneCameraServer.list_local_lan_ips()
            self.assertFalse(any(item["ip"].endswith(".local") for item in lan_list))


if __name__ == "__main__":
    unittest.main()
