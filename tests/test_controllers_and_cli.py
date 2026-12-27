"""
Modular unit tests for CLI entry point (`main.py`), lazy package exports (`sensor`),
and UI controllers (`CameraController`, `DeviceController`, `SessionController`) without hardware.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import sensor
import version
from sensor.config_manager import ConfigManager, DEFAULT_CONFIG, get_app_data_dir, is_portable_mode


class TestControllersAndCLI(unittest.TestCase):
    def test_cli_version_and_help(self):
        env = dict(os.environ)
        with tempfile.TemporaryDirectory(prefix="legacy_cli_test_") as td:
            env["APPDATA"] = td
            env.pop("LEGACY_PSCAM_PORTABLE", None)

            proc_ver = subprocess.run(
                [sys.executable, str(ROOT_DIR / "main.py"), "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
            self.assertEqual(proc_ver.returncode, 0, msg=proc_ver.stderr)
            self.assertIn(version.__version__, proc_ver.stdout)
            self.assertIn(version.APP_NAME, proc_ver.stdout)

            proc_help = subprocess.run(
                [sys.executable, str(ROOT_DIR / "main.py"), "--help"],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
            self.assertEqual(proc_help.returncode, 0, msg=proc_help.stderr)
            self.assertIn("--portable", proc_help.stdout)
            self.assertIn("--mode", proc_help.stdout)
            self.assertIn("--camera", proc_help.stdout)

    def test_portable_mode_env_flag(self):
        prev = os.environ.get("LEGACY_PSCAM_PORTABLE")
        try:
            os.environ["LEGACY_PSCAM_PORTABLE"] = "1"
            self.assertTrue(is_portable_mode())
            self.assertEqual(get_app_data_dir(portable=True), ROOT_DIR)
        finally:
            if prev is None:
                os.environ.pop("LEGACY_PSCAM_PORTABLE", None)
            else:
                os.environ["LEGACY_PSCAM_PORTABLE"] = prev

    def test_sensor_lazy_exports_complete(self):
        for submod in ("gesture_win32", "phone_controller", "qr_encoder", "tls_manager", "psmove_shared_memory"):
            mod = getattr(sensor, submod)
            self.assertIsNotNone(mod)
        for sym in ("avg", "lerp", "suppress_duplicate_poses", "QRCodeGenerator", "SelfSignedTLSManager", "PSMoveSharedMemory"):
            self.assertIn(sym, sensor.__all__)
            self.assertIsNotNone(getattr(sensor, sym))

    def test_controllers_smoke_without_hardware(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.controllers import SensorAppController, CameraController, DeviceController, SessionController

        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="legacy_ctrl_test_") as td:
            cfg_mgr = ConfigManager(config_path=Path(td) / "config.json")
            cfg_mgr.set("camera_mode", "webcam")
            cfg_mgr.set("phone_cam_port", 0)

            cam_ctrl = CameraController(cfg_mgr)
            self.assertFalse(cam_ctrl.is_camera_accessible())
            self.assertIsInstance(cam_ctrl.get_hardware_snapshot(), tuple)

            dev_ctrl = DeviceController(cfg_mgr)
            self.assertFalse(dev_ctrl.is_connecting_ds4)
            self.assertIsInstance(dev_ctrl.get_ds4_readout(), dict)

            sess_ctrl = SessionController(cfg_mgr)
            self.assertFalse(sess_ctrl.is_tracking_active)

            app_ctrl = SensorAppController(config_manager=cfg_mgr)
            app_ctrl.camera.camera_list = []
            ok, err_title, err_msg = app_ctrl.validate_pre_tracking()
            self.assertFalse(ok)
            self.assertTrue(len(err_title) > 0 and len(err_msg) > 0)

            app_ctrl.cleanup()
            sess_ctrl.cleanup()
            dev_ctrl.cleanup()
            cam_ctrl.set_closing(True)

    def test_gui_qt_mixins_and_signal_slot_wiring(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI
        from ui.mixins import (
            UIDeviceReadoutMixin,
            UICameraHandlersMixin,
            UIPhoneHandlersMixin,
            UIDS4HandlersMixin,
            UITrackingHandlersMixin,
        )

        for mixin_cls in (
            UIDeviceReadoutMixin,
            UICameraHandlersMixin,
            UIPhoneHandlersMixin,
            UIDS4HandlersMixin,
            UITrackingHandlersMixin,
        ):
            self.assertTrue(issubclass(LegacySensorQtGUI, mixin_cls))

        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="legacy_gui_mixin_test_") as td:
            prev_appdata = os.environ.get("APPDATA")
            os.environ["APPDATA"] = td
            try:
                app_dir = Path(td) / "LegacyPSCam_Sensor"
                app_dir.mkdir(parents=True, exist_ok=True)
                import json
                seed = dict(DEFAULT_CONFIG)
                seed["phone_cam_port"] = 0
                (app_dir / "config.json").write_text(json.dumps(seed), encoding="utf-8")

                win = LegacySensorQtGUI(auto_discover=False)
                try:
                    # Emit cross-mixin signals to verify PySide6 @Slot binding on all mixins
                    win.cameras_refreshed_signal.emit([])
                    win.model_download_signal.emit("full", 50, "downloading")
                    self.assertIn("50%", win.lbl_model_dl_status.text())
                    win.model_download_signal.emit("full", 100, "done")
                    self.assertIn("Ready", win.lbl_model_dl_status.text())
                    # Legacy alias 'competitive' maps cleanly to 'balanced'
                    win._select_calib_preset("competitive")
                    self.assertEqual(win.cfg["tracking_preset"], "balanced")

                    # Performance preset syncs manual controls to low-end PC settings (Full AI only)
                    win._select_calib_preset("performance")
                    self.assertEqual(win.cfg["tracking_preset"], "performance")
                    self.assertEqual(win.cfg["pose_model"], "full")
                    self.assertEqual(win.cfg["infer_quality_mode"], "low")
                    self.assertEqual(win.cfg["segmentation_mode"], "fast")
                    self.assertTrue(win.cfg["person_lock_enabled"])
                    self.assertFalse(hasattr(win, "cb_ai_model"))
                    self.assertEqual(win.cb_infer_quality.currentIndex(), 0)
                    self.assertEqual(win.cb_silhouette_mode.currentIndex(), 0)
                    self.assertEqual(win.cb_player_lock.currentIndex(), 0)

                    # Manual dropdown change MUST automatically switch preset to 'custom'
                    win.cb_player_lock.setCurrentIndex(1)  # Disabled
                    self.assertEqual(win.cfg["tracking_preset"], "custom")
                    self.assertEqual(win.current_calib_preset, "custom")
                    self.assertFalse(win.cfg["person_lock_enabled"])
                    self.assertFalse(win.cfg["dancer_lock_enabled"])
                    self.assertTrue(win.calib_cards["custom"]._is_active)
                    self.assertFalse(win.calib_cards["performance"]._is_active)

                    # All 4 preset cards (performance, balanced, high, custom) now display crisp SVG icons
                    for preset_key in ("performance", "balanced", "high", "custom"):
                        self.assertFalse(win.calib_cards[preset_key].lbl_icon.isHidden())

                    # Clicking Balanced restores recommended defaults cleanly
                    win._select_calib_preset("balanced")
                    self.assertEqual(win.cfg["tracking_preset"], "balanced")
                    self.assertEqual(win.cfg["infer_quality_mode"], "auto")
                    self.assertEqual(win.cfg["segmentation_mode"], "fast")
                    self.assertTrue(win.cfg["person_lock_enabled"])
                    self.assertTrue(win.calib_cards["balanced"]._is_active)
                finally:
                    win.controller.cleanup()
                    win.close()
            finally:
                if prev_appdata is None:
                    os.environ.pop("APPDATA", None)
                else:
                    os.environ["APPDATA"] = prev_appdata

    def test_pages_package_and_ds4_scoring_bridge_visibility(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI
        from ui.pages import (
            UIPagesMixin,
            UIVideoPageMixin,
            UITrackingPageMixin,
            ExperimentalPage,
            UIDS4PageMixin,
        )

        for page_mixin in (
            UIVideoPageMixin,
            UITrackingPageMixin,
            UIDS4PageMixin,
        ):
            self.assertTrue(issubclass(UIPagesMixin, page_mixin))
            self.assertTrue(issubclass(LegacySensorQtGUI, page_mixin))
        self.assertIsNotNone(ExperimentalPage)

        _ = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory(prefix="legacy_ds4_sb_test_") as td:
            prev_appdata = os.environ.get("APPDATA")
            os.environ["APPDATA"] = td
            try:
                app_dir = Path(td) / "LegacyPSCam_Sensor"
                app_dir.mkdir(parents=True, exist_ok=True)
                import json
                seed = dict(DEFAULT_CONFIG)
                seed["phone_cam_port"] = 0
                (app_dir / "config.json").write_text(json.dumps(seed), encoding="utf-8")

                win = LegacySensorQtGUI(auto_discover=False)
                try:
                    # PlayStation Move Emulator card MUST live inside ds4_info_frame so it only shows when DS4 is connected
                    self.assertIs(win.psmove_bridge_box.parent(), win.ds4_info_frame)
                    self.assertTrue(win.ds4_info_frame.isHidden())
                    self.assertFalse(win.ds4_disconnected_box.isHidden())
                    # Visual DualShock 4 grip guide card MUST always be present with a valid HiDPI pixmap
                    from assets import ICON_DS4_GRIP_GUIDE_PATH
                    self.assertTrue(ICON_DS4_GRIP_GUIDE_PATH.exists())
                    self.assertTrue(hasattr(win, "ds4_grip_guide_box"))
                    self.assertFalse(win.ds4_grip_guide_box.isHidden())
                    self.assertFalse(win.lbl_ds4_grip_img.pixmap().isNull())
                    # Switching to ds4 mode without controller (hermetically mocked even if a real DS4 is paired)
                    win.controller.devices.connect_ds4_async = lambda *a, **kw: None
                    win.controller.devices.get_ds4_readout = lambda: {
                        "is_connected": False,
                        "is_connecting": False,
                        "is_usb": False,
                        "battery_pct": 0,
                        "is_charging": False,
                        "sample_rate_hz": 0.0,
                        "accel_g": (0.0, 0.0, 0.0),
                        "imu_frozen": False,
                        "controller_name": "DualShock 4",
                        "psmove_streaming": False,
                    }
                    win._set_mode("ds4")
                    win._update_ds4_ui_readout()
                    self.assertTrue(win.ds4_info_frame.isHidden())
                    self.assertFalse(win.psmove_bridge_box.isVisible())
                finally:
                    win.controller.cleanup()
                    win.close()
            finally:
                if prev_appdata is None:
                    os.environ.pop("APPDATA", None)
                else:
                    os.environ["APPDATA"] = prev_appdata

    def test_camera_cancel_warmup_nonblocking_and_serialized(self):
        import threading
        import time
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.controllers import CameraController

        _ = QApplication.instance() or QApplication([])
        gate = threading.Event()

        class _SlowFakeCamera:
            def __init__(self):
                self.released = False

            def release(self):
                gate.wait(2.0)   # a slow DirectShow release: it ends when the test opens the gate
                self.released = True

        with tempfile.TemporaryDirectory(prefix="legacy_warmup_cancel_test_") as td:
            cfg_mgr = ConfigManager(config_path=Path(td) / "config.json")
            cam_ctrl = CameraController(cfg_mgr)
            fake_cam = _SlowFakeCamera()
            cam_ctrl._prewarmed_camera = fake_cam
            opener = threading.Timer(0.05, gate.set)
            try:
                t0 = time.perf_counter()
                cam_ctrl.cancel_warmup(sync=False)
                elapsed = time.perf_counter() - t0

                # Must return immediately without blocking the Qt UI thread
                self.assertLess(elapsed, 0.05, f"cancel_warmup(sync=False) blocked UI thread for {elapsed*1000:.1f}ms")
                self.assertFalse(fake_cam.released, "Slow camera release should still be running in background")

                # take_prewarmed_camera() must serialize behind _closer_thread so DirectShow handles never collide:
                # the release only finishes 50 ms into the call, so returning early leaves it unreleased
                opener.start()
                taken = cam_ctrl.take_prewarmed_camera()
                self.assertIsNone(taken)
                self.assertTrue(fake_cam.released, "take_prewarmed_camera() did not wait for closer thread to finish")
            finally:
                opener.cancel()
                gate.set()
                cam_ctrl.set_closing(True)

    def test_ds4_dpad_synthetic_flick_and_physical_ds4_hide_flag(self):
        from sensor.ds4_controller import DS4DpadFlickController, extract_vid_pid_from_path
        from sensor.psmove_shared_memory import (
            PSMOVE_BTN_TRIGGER,
            PSMOVE_FLAG_HIDE_DS4,
            PSMoveSharedMemory,
        )

        # USB & Bluetooth HID VID/PID parsing
        self.assertEqual(
            extract_vid_pid_from_path(r"\\?\hid#vid_054c&pid_09cc#8&1234#{4d1e55b2}"),
            (0x054C, 0x09CC),
        )
        self.assertEqual(
            extract_vid_pid_from_path(r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&05c4#9"),
            (0x054C, 0x05C4),
        )
        self.assertEqual(extract_vid_pid_from_path(""), (0, 0))

        # D-Pad synthetic Hold-T + Flick state machine (press -> sweep -> release -> auto-repeat)
        ctrl = DS4DpadFlickController()
        self.assertIsNone(ctrl.update(None, 0.0))
        pre = ctrl.update("up", 1.000)
        self.assertIsNotNone(pre)
        self.assertEqual(pre[2], PSMOVE_BTN_TRIGGER)
        self.assertEqual(pre[3], 255)
        mid = ctrl.update("up", 1.034)
        self.assertIsNotNone(mid)
        self.assertGreater(mid[1][0], 3000)  # +gx upward pitch flick
        post = ctrl.update("up", 1.065)
        self.assertIsNotNone(post)
        self.assertEqual(post[2], 0)
        self.assertEqual(post[3], 0)
        self.assertIsNone(ctrl.update("up", 1.100))
        # Holding D-Pad triggers smooth auto-repeat at >= 0.24s
        rep = ctrl.update("up", 1.270)
        self.assertIsNotNone(rep)
        self.assertEqual(rep[2], PSMOVE_BTN_TRIGGER)

        # Rapid repeated D-Pad clicks (3 fast taps inside 100ms) must queue cleanly and
        # emit 3 distinct Hold-T -> Sweep -> Release-T cycles with zero dropped or merged taps!
        ctrl.reset()
        t_start = 2.000
        # Tap 1 at 2.000, release at 2.020, Tap 2 at 2.040, release at 2.055, Tap 3 at 2.070, release at 2.085
        tap_schedule = [
            (2.000, "down"), (2.020, None),
            (2.040, "down"), (2.055, None),
            (2.070, "down"), (2.085, None),
        ]
        t_releases = 0
        t_presses = 0
        prev_trig = 0
        for step_ms in range(0, 320, 4):
            t_now = t_start + (step_ms / 1000.0)
            cur_dir = None
            for ev_t, ev_d in tap_schedule:
                if t_now >= ev_t:
                    cur_dir = ev_d
            out = ctrl.update(cur_dir, t_now)
            trig_now = out[3] if out is not None else 0
            if prev_trig == 0 and trig_now == 255:
                t_presses += 1
            elif prev_trig == 255 and trig_now == 0:
                t_releases += 1
            prev_trig = trig_now
        self.assertEqual(t_presses, 3, f"Expected 3 distinct rapid D-Pad flick pulses, got {t_presses}")
        self.assertEqual(t_releases, 3, f"Expected 3 clean T-releases between rapid taps, got {t_releases}")

        # VerifyPSM1 128B shared memory carries PSMOVE_FLAG_HIDE_DS4 + exact hide_vid/hide_pid
        shm = PSMoveSharedMemory(name=f"Local\\LegacyPSMoveState_DS4Hide_{os.getpid()}")
        try:
            shm.write_state(
                active=True,
                flags=PSMOVE_FLAG_HIDE_DS4,
                hide_vid=0x054C,
                hide_pid=0x09CC,
            )
            st = shm.read_sensor_state()
            self.assertTrue(st["active"])
            self.assertEqual(st["flags"], PSMOVE_FLAG_HIDE_DS4)
            self.assertEqual(st["hide_vid"], 0x054C)
            self.assertEqual(st["hide_pid"], 0x09CC)
        finally:
            shm.close()

    def test_rumble_telemetry_csv_and_session_log_contract(self):
        import csv
        import inspect
        from sensor.ds4_controller import DS4State
        from sensor.phone_controller import PhoneControllerServer
        from sensor.session_logger import SessionLogger, TELEMETRY_CSV_HEADER
        from sensor.tracking_session import run_phone_controller_session

        self.assertIn(",rumble_game,rumble_ctrl,", TELEMETRY_CSV_HEADER)
        self.assertIn(",gpu_backend,gpu_preproc_ms,infer_ms,", TELEMETRY_CSV_HEADER)
        self.assertTrue(TELEMETRY_CSV_HEADER.strip().endswith("coasting,missing_joints"))

        # DS4State tracks both game-sent and controller-applied rumble
        st_ds4 = DS4State()
        self.assertEqual(st_ds4.psmove_rumble, 0)
        self.assertEqual(st_ds4.psmove_rumble_applied, 0)

        # PhoneControllerServer status exposes rumble_game & rumble_ctrl per slot and top-level
        srv = PhoneControllerServer(port=0)
        st_pc = srv.get_status()
        self.assertIn("rumble_game", st_pc)
        self.assertIn("rumble_ctrl", st_pc)
        self.assertIn("rumble_game", st_pc["slots"][0])
        self.assertIn("rumble_ctrl", st_pc["slots"][0])

        # Verify run_phone_controller_session passes valid btn_override (no broken controller_btn kwarg)
        src_pc = inspect.getsource(run_phone_controller_session)
        self.assertNotIn("controller_btn=", src_pc)
        self.assertIn("rumble_game=", src_pc)
        self.assertIn("rumble_ctrl=", src_pc)

        with tempfile.TemporaryDirectory(prefix="legacy_rumble_tel_") as td:
            logger = SessionLogger(logs_dir=td)
            logger.initialize(wipe_old_logs=True, backup_previous=False)
            logger.start_telemetry_tracking(source="ds4", song_name="GoldMoveTest")
            logger.record_telemetry_sample(
                ts_ms=1700000001000,
                source="ds4",
                is_tracked=True,
                ax=0.2,
                ay=1.1,
                az=0.3,
                cam_fps=250.0,
                game_feedback="rumble=255/255",
                btn_override="r1",
                rumble_game=255,
                rumble_ctrl=255,
            )
            logger.record_telemetry_sample(
                ts_ms=1700000001050,
                source="phone_ctrl",
                is_tracked=True,
                ax=0.1,
                ay=0.9,
                az=0.2,
                cam_fps=60.0,
                game_feedback="in_song=1;rumble=220/220",
                btn_override="",
                rumble_game=220,
                rumble_ctrl=220,
            )
            logger.log_rumble_event(
                source="ds4",
                game_rumble=255,
                ctrl_rumble=255,
                prev_game_rumble=0,
                prev_ctrl_rumble=0,
                rgb=(0, 112, 209),
                slot=1,
                fb_seq=42,
                output_reports=41,
            )
            logger.log_rumble_event(
                source="ds4",
                game_rumble=0,
                ctrl_rumble=0,
                prev_game_rumble=255,
                prev_ctrl_rumble=255,
                duration_ms=640.0,
                peak_game=255,
                peak_ctrl=255,
                rgb=(0, 112, 209),
                slot=1,
                fb_seq=43,
                output_reports=42,
            )
            logger.stop_telemetry_tracking({"rumble_peak_game": 255, "rumble_peak_ctrl": 255})
            logger.close()

            with open(Path(td, "session_telemetry.csv"), "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["rumble_game"], "255")
            self.assertEqual(rows[0]["rumble_ctrl"], "255")
            self.assertEqual(rows[0]["controller_btn"], "r1")
            self.assertEqual(rows[1]["rumble_game"], "220")
            self.assertEqual(rows[1]["rumble_ctrl"], "220")

            log_txt = Path(td, "session.log").read_text(encoding="utf-8")
            self.assertIn("[RUMBLE", log_txt)
            self.assertIn("[DS4:P1] game=0->255 ctrl=0->255", log_txt)
            self.assertIn("pulse_dur=640ms peak=255/255", log_txt)


if __name__ == "__main__":
    unittest.main()
