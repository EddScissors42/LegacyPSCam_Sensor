"""
Behavioral tests for tracking_session lifecycle, PS4 native backend
(firmware_manager + driver_installer), and unified Legacy20 DLL verification.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakePoseSlot:
    def __init__(self):
        self.body_cache = mock.MagicMock()
        self.body_cache.get_summary.return_value = {"bones_cm": {}, "learning_pct": 0}
        self.calibrator = mock.MagicMock()
        self.calibrator.stereo_baseline_z = None
        self.calibrator.is_calibrated = False
        self.calibrator.calibration_tier = 1
        self.calibrator.camera_pitch_deg = 0.0


class _FakeMultiResult:
    def __init__(self):
        self.any_tracked = False
        self.tracked_mask = 0
        self.primary_player = None
        self.players = []
        self.player_index_mask = np.zeros((240, 320), dtype=np.uint8)
        self.player_mask = self.player_index_mask
        self.body_index_mask = self.player_index_mask


class TestTrackingSessionLifecycle(unittest.TestCase):
    def test_fit_window_size_preserves_aspect_and_clamps(self):
        from sensor.tracking_session import fit_window_size

        self.assertEqual(fit_window_size(1280, 800, max_w=1280, max_h=800), (1280, 800))
        w169, h169 = fit_window_size(1920, 1080, max_w=1280, max_h=800)
        self.assertEqual((w169, h169), (1280, 720))
        w_small, h_small = fit_window_size(160, 120)
        self.assertGreaterEqual(w_small, 320)
        self.assertGreaterEqual(h_small, 240)
        w_port, h_port = fit_window_size(720, 1280, max_w=1280, max_h=800)
        self.assertLessEqual(h_port, 800)
        self.assertLessEqual(w_port, 1280)

    def test_run_tracking_session_clean_stop_and_cleanup(self):
        import sensor.tracking_session as ts

        stop_event = threading.Event()
        read_calls = {"n": 0}
        close_called = {"n": 0}

        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        class _FakeCamera:
            def __init__(self, **kwargs):
                self.running = True
                self.released = False
                self.fps = 30.0
                self.actual_w = 640
                self.actual_h = 480
                self.active_backend = "mock"
                self.is_pscam = False

            def read(self, only_new=False):
                read_calls["n"] += 1
                if read_calls["n"] >= 2:
                    stop_event.set()
                return True, fake_frame, 30.0

            def get_frame(self):
                read_calls["n"] += 1
                if read_calls["n"] >= 2:
                    stop_event.set()
                return fake_frame, None, 30.0

            def read_stereo(self, only_new=False):
                return None

            def get_stereo_pair(self):
                return None, None

            def release(self):
                self.released = True
                self.running = False

        fake_cam_instance = _FakeCamera()
        fake_tracker = mock.MagicMock()
        fake_tracker.slots = [_FakePoseSlot(), _FakePoseSlot()]
        fake_tracker.calibrator = fake_tracker.slots[0].calibrator
        fake_tracker.face_ptz = mock.MagicMock(valid=False, cx=0.5, cy=0.38, target_u=0.5, target_v=0.25, current_zoom=1.0)
        fake_tracker.process_frame_multi.return_value = _FakeMultiResult()

        fake_bridge = mock.MagicMock()
        fake_overlay = mock.MagicMock()
        fake_overlay.pip_mode = False
        fake_overlay.debug_overlay = False
        fake_overlay.compose_video_on_canvas.return_value = (
            np.zeros((480, 640, 3), dtype=np.uint8),
            (0, 0, 640, 480),
            [],
            {},
        )
        fake_overlay.draw_hud.side_effect = lambda img, **kw: img
        fake_overlay.draw_gesture_feedback.side_effect = lambda img, *a, **kw: img

        cfg = {
            "camera_mode": "webcam",
            "camera_index": 0,
            "webcam_preset": "640x480 @ 30 FPS",
            "emulate_kinect_enabled": False,
            "max_players": 1,
            "pose_model": "lite",
        }

        with (
            mock.patch.object(ts, "LatestFrameCamera", return_value=fake_cam_instance),
            mock.patch.object(ts, "get_kinect_bridge", return_value=fake_bridge),
            mock.patch.object(ts, "set_high_resolution_timer"),
            mock.patch.object(ts, "set_realtime_process_qos"),
            mock.patch.object(ts, "apply_window_icon"),
            mock.patch("sensor.pose_tracker.PoseTracker", return_value=fake_tracker),
            mock.patch("sensor.tracking_overlay.TrackingOverlay", return_value=fake_overlay),
            mock.patch.object(ts.cv2, "namedWindow"),
            mock.patch.object(ts.cv2, "resizeWindow"),
            mock.patch.object(ts.cv2, "imshow"),
            mock.patch.object(ts.cv2, "waitKey", return_value=255),
            mock.patch.object(ts.cv2, "getWindowProperty", return_value=1.0),
            mock.patch.object(ts.cv2, "destroyWindow"),
        ):
            ok = ts.run_tracking_session(
                cfg,
                on_close_callback=lambda: close_called.__setitem__("n", close_called["n"] + 1),
                stop_event=stop_event,
            )

        self.assertTrue(ok)
        self.assertGreaterEqual(read_calls["n"], 2)
        self.assertGreaterEqual(fake_tracker.process_frame_multi.call_count, 1)
        self.assertTrue(fake_cam_instance.released)
        fake_tracker.close.assert_called_once()
        fake_bridge.write_empty.assert_called()
        self.assertEqual(close_called["n"], 1)

    def test_run_tracking_session_camera_open_failure_triggers_early_cleanup(self):
        import sensor.tracking_session as ts

        fake_bridge = mock.MagicMock()
        close_called = {"n": 0}
        cfg = {
            "camera_mode": "webcam",
            "camera_index": 0,
            "webcam_preset": "640x480 @ 30 FPS",
            "emulate_kinect_enabled": False,
        }

        with (
            mock.patch.object(ts, "LatestFrameCamera", side_effect=RuntimeError("mock camera failure")),
            mock.patch.object(ts, "get_kinect_bridge", return_value=fake_bridge),
            mock.patch.object(ts, "set_high_resolution_timer"),
            mock.patch.object(ts, "set_realtime_process_qos"),
        ):
            ok = ts.run_tracking_session(
                cfg,
                on_close_callback=lambda: close_called.__setitem__("n", close_called["n"] + 1),
            )

        self.assertFalse(ok)
        fake_bridge.write_empty.assert_called_once()
        self.assertEqual(close_called["n"], 1)


class TestPS4FirmwareManager(unittest.TestCase):
    def test_validate_firmware_bytes_rejects_wrong_size_and_corrupt_payload(self):
        from sensor.ps4_backend.constants import FIRMWARE_SIZE
        from sensor.ps4_backend.firmware_manager import PS4FirmwareManager

        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b""))
        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b"\x00" * 16))
        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b"\x00" * FIRMWARE_SIZE))
        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b"\xAA" * (FIRMWARE_SIZE + 1)))

    def test_validate_firmware_bytes_accepts_matching_hashes_and_rejects_bitflip(self):
        import sensor.ps4_backend.firmware_manager as fm_mod

        blob = bytes((i * 31 + 7) & 0xFF for i in range(256))
        sha1 = hashlib.sha1(blob).hexdigest().lower()
        sha256 = hashlib.sha256(blob).hexdigest().lower()

        tampered = bytearray(blob)
        tampered[128] ^= 0x01

        with (
            mock.patch.object(fm_mod, "FIRMWARE_SIZE", len(blob)),
            mock.patch.object(fm_mod, "FIRMWARE_SHA1", sha1),
            mock.patch.object(fm_mod, "FIRMWARE_SHA256", sha256),
        ):
            self.assertTrue(fm_mod.PS4FirmwareManager.validate_firmware_bytes(blob))
            self.assertFalse(fm_mod.PS4FirmwareManager.validate_firmware_bytes(bytes(tampered)))

    def test_locate_valid_firmware_stages_into_primary_cache(self):
        import sensor.ps4_backend.firmware_manager as fm_mod

        blob = b"OV580-SYNTHETIC-FW-BLOB" * 16
        sha1 = hashlib.sha1(blob).hexdigest().lower()
        sha256 = hashlib.sha256(blob).hexdigest().lower()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary_dir = root / "primary"
            fallback_dir = root / "fallback"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            (fallback_dir / fm_mod.FIRMWARE_FILENAME).write_bytes(blob)

            primary_file = primary_dir / fm_mod.FIRMWARE_FILENAME
            with (
                mock.patch.object(fm_mod, "FIRMWARE_SIZE", len(blob)),
                mock.patch.object(fm_mod, "FIRMWARE_SHA1", sha1),
                mock.patch.object(fm_mod, "FIRMWARE_SHA256", sha256),
                mock.patch.object(fm_mod.PS4FirmwareManager, "get_primary_firmware_path", return_value=primary_file),
                mock.patch.object(
                    fm_mod.PS4FirmwareManager,
                    "get_candidate_directories",
                    return_value=[primary_dir, fallback_dir],
                ),
            ):
                loaded = fm_mod.PS4FirmwareManager.locate_valid_firmware()
                self.assertEqual(loaded, blob)
                self.assertTrue(primary_file.is_file())
                self.assertEqual(primary_file.read_bytes(), blob)

    def test_ensure_firmware_respects_allow_download_false(self):
        import sensor.ps4_backend.firmware_manager as fm_mod

        with (
            mock.patch.object(fm_mod.PS4FirmwareManager, "locate_valid_firmware", return_value=None),
            mock.patch.object(fm_mod.PS4FirmwareManager, "download_firmware") as dl_mock,
        ):
            res = fm_mod.PS4FirmwareManager.ensure_firmware(allow_download=False)
            self.assertIsNone(res)
            dl_mock.assert_not_called()


class TestPS4DriverInstaller(unittest.TestCase):
    def tearDown(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        PS4DriverInstaller.invalidate_cache()

    def test_get_inf_path_points_to_existing_repo_inf(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        inf_path = PS4DriverInstaller.get_inf_path()
        self.assertEqual(inf_path.name, "legacy_pscam_device.inf")
        self.assertTrue(inf_path.is_file(), f"Missing INF file at {inf_path}")

    def test_verify_driver_status_reports_needs_install_without_uac(self):
        import sensor.ps4_backend.driver_installer as di_mod

        with (
            mock.patch.object(di_mod, "enumerate_present_device_ids", return_value=[r"USB\VID_05A9&PID_0580\0001"]),
            mock.patch.object(di_mod, "find_ps4_device_paths", return_value=[]),
            mock.patch.object(di_mod.PS4DriverInstaller, "query_published_inf_packages", return_value=[]),
        ):
            status = di_mod.PS4DriverInstaller.verify_driver_status()

        self.assertTrue(status["hardware_connected"])
        self.assertFalse(status["winusb_interface_active"])
        self.assertFalse(status["driver_store_staged"])
        self.assertTrue(status["needs_install"])
        self.assertTrue(status["inf_file_present"])

    def test_verify_driver_status_ready_when_winusb_active(self):
        import sensor.ps4_backend.driver_installer as di_mod

        with (
            mock.patch.object(di_mod, "enumerate_present_device_ids", return_value=[r"USB\VID_05A9&PID_058A\0001"]),
            mock.patch.object(di_mod, "find_ps4_device_paths", return_value=[r"\\?\usb#vid_05a9&pid_058a#0001"]),
            mock.patch.object(
                di_mod.PS4DriverInstaller,
                "query_published_inf_packages",
                return_value=[{"published_name": "oem42.inf", "original_name": "legacy_pscam_device.inf", "is_own": True}],
            ),
        ):
            status = di_mod.PS4DriverInstaller.verify_driver_status()

        self.assertTrue(status["hardware_connected"])
        self.assertTrue(status["winusb_interface_active"])
        self.assertTrue(status["driver_store_staged"])
        self.assertFalse(status["needs_install"])

    def test_cache_invalidation_resets_fields(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        with PS4DriverInstaller._cache_lock:
            PS4DriverInstaller._fast_store_cached = True
            PS4DriverInstaller._fast_store_ts = 12345.0
            PS4DriverInstaller._inf_cache_data = [{"published_name": "oem1.inf"}]
            PS4DriverInstaller._inf_cache_ts = 12345.0

        PS4DriverInstaller.invalidate_cache()
        self.assertIsNone(PS4DriverInstaller._fast_store_cached)
        self.assertEqual(PS4DriverInstaller._fast_store_ts, 0.0)
        self.assertIsNone(PS4DriverInstaller._inf_cache_data)
        self.assertEqual(PS4DriverInstaller._inf_cache_ts, 0.0)


class TestUnifiedLegacy20Build(unittest.TestCase):
    def test_build_dlls_check_all_four_targets_and_no_legacy10(self):
        from tools.build_dlls import TARGETS, TOOLS_DIR, inspect_pe_exports

        self.assertEqual(len(TARGETS), 4)
        self.assertFalse((TOOLS_DIR / "Legacy10.dll").exists())
        self.assertFalse((TOOLS_DIR / "Legacy10_x64.dll").exists())
        self.assertFalse((TOOLS_DIR / "Kinect10.dll").exists())

        for spec in TARGETS:
            dll_path = TOOLS_DIR / spec["name"]
            self.assertTrue(dll_path.is_file(), f"Missing target DLL: {dll_path}")
            for src in spec["sources"]:
                self.assertTrue(src.is_file(), f"Missing C++ source/def: {src}")
            magic, exports = inspect_pe_exports(dll_path)
            self.assertEqual(magic, spec["pe_magic"], f"Wrong PE magic for {spec['name']}")
            for req in spec["required_exports"]:
                self.assertIn(req, exports, f"{spec['name']} missing export {req}")


if __name__ == "__main__":
    unittest.main()
