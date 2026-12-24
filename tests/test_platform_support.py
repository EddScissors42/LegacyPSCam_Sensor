"""
Platform layer (sensor/platform_support.py) and the macOS code paths.

These run on every platform: the macOS behaviour is exercised on Windows too by swapping the platform
capabilities, so a change that breaks the Mac port fails here even when nobody has a Mac at hand.
"""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sensor.platform_support as ps
from sensor import ipc_names

REPO = Path(__file__).resolve().parent.parent
MAC_CAPS = dataclasses.replace(
    ps.CAPABILITIES,
    game_hook=False, named_shared_memory=False, ps4_camera=False, ds4_hid=False, framebus=False,
    gesture_input=False, opencv_window_thread=False,
)


class _TempIpcDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lpsc_ipc_")
        self._env = mock.patch.dict(os.environ, {ps.IPC_DIR_ENV: self._tmp.name})
        self._env.start()
        self._caps = mock.patch.object(ps, "CAPABILITIES", MAC_CAPS)
        self._caps.start()

    def tearDown(self):
        self._caps.stop()
        self._env.stop()
        self._tmp.cleanup()


class TestDataDirectories(unittest.TestCase):
    def test_override_then_appdata_then_platform_default(self):
        with mock.patch.dict(os.environ, {ps.DATA_DIR_ENV: "/tmp/lpsc-data", "APPDATA": "/tmp/appdata"}):
            self.assertEqual(ps.user_data_root(), Path("/tmp/lpsc-data"))
        with mock.patch.dict(os.environ, {"APPDATA": "/tmp/appdata"}):
            os.environ.pop(ps.DATA_DIR_ENV, None)
            self.assertEqual(ps.user_data_root(), Path("/tmp/appdata") / ps.APP_DIR_NAME)

    def test_macos_default_is_application_support(self):
        with mock.patch.object(ps, "IS_WINDOWS", False), mock.patch.object(ps, "IS_MACOS", True):
            self.assertEqual(
                ps.default_data_root(), Path.home() / "Library" / "Application Support" / ps.APP_DIR_NAME
            )

    def test_config_manager_uses_the_platform_folder(self):
        from sensor.config_manager import get_app_data_dir

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {ps.DATA_DIR_ENV: d}):
            self.assertEqual(get_app_data_dir(portable=False), Path(d))

    def test_ipc_dir_defaults_inside_the_data_folder(self):
        with mock.patch.dict(os.environ, {ps.DATA_DIR_ENV: "/tmp/lpsc-data"}):
            os.environ.pop(ps.IPC_DIR_ENV, None)
            self.assertEqual(ps.ipc_dir(), Path("/tmp/lpsc-data") / "ipc")

    def test_windows_keeps_every_feature(self):
        if not ps.IS_WINDOWS:
            self.skipTest("checks the Windows capability table")
        self.assertTrue(all(dataclasses.asdict(ps.CAPABILITIES).values()))


class TestFileBackedChannels(_TempIpcDir):
    def test_channel_file_has_the_contract_size_and_is_shared(self):
        name, size = "Local\\LegacyWebcamKinectBody25", 4976
        a = ipc_names.open_shared_channel(name, size)
        b = ipc_names.open_shared_channel(name, size)
        try:
            path = ipc_names.channel_file_path(name)
            self.assertTrue(path.is_file())
            self.assertEqual(path.stat().st_size, size)
            a[0:4] = b"JDB2"
            a.flush()
            self.assertEqual(bytes(b[0:4]), b"JDB2", "two maps of one channel must see the same bytes")
        finally:
            a.close()
            b.close()

    def test_file_names_match_the_macos_test_kit(self):
        sys.path.insert(0, str(REPO / "tools" / "macos_test_kit" / "common"))
        try:
            import lpsc_kit_common as kit
        finally:
            sys.path.pop(0)
        for _cid, name, _size, _kind in kit.CHANNELS:
            self.assertEqual(ipc_names.channel_file_name(name), kit.file_name_for(name), name)

    def test_kinect_bridge_writes_a_consistent_pose_into_the_file(self):
        from sensor.kinect_shared_memory import BODY25_SHARED_SIZE, KinectBody25SharedMemory, body25_from_joints

        ksm = KinectBody25SharedMemory()
        try:
            self.assertTrue(ksm.is_connected)
            joints = [(0.1 * i, 0.2, 2.0, 1.0) for i in range(25)]
            ksm.write_bodies([body25_from_joints(joints)], tracked=True)
            raw = ipc_names.channel_file_path(ksm.tagname).read_bytes()
            self.assertEqual(len(raw), BODY25_SHARED_SIZE)
            magic, version, seq, tracked = struct.unpack_from("<IIII", raw, 0)
            self.assertEqual(magic, 0x3242444A)
            self.assertEqual(seq % 2, 0, "seqlock must be even (consistent) after a write")
            self.assertEqual(tracked, 1)
        finally:
            ksm.close()

    def test_psmove_slot_opens_without_named_mappings(self):
        from sensor.psmove_shared_memory import PSMOVE_SHARED_SIZE, PSMoveSharedMemory

        shm = PSMoveSharedMemory()
        try:
            self.assertEqual(ipc_names.channel_file_path(shm.name).stat().st_size, PSMOVE_SHARED_SIZE)
        finally:
            shm.close()


class TestGameHookWithoutWindows(unittest.TestCase):
    def test_daemon_is_inert_and_says_why(self):
        from sensor.kinect_emulator import KinectEmulatorDaemon

        with mock.patch.object(ps, "CAPABILITIES", MAC_CAPS):
            d = KinectEmulatorDaemon({"emulate_kinect_enabled": True})
        self.assertFalse(d.available)
        d.start()
        st = d.get_status()
        self.assertFalse(st["running"])
        self.assertFalse(st["available"])
        self.assertEqual(st["last_error_code"], "platform_unsupported")
        d.stop()


class TestMacCameraNames(unittest.TestCase):
    def test_names_follow_opencv_avfoundation_order(self):
        from sensor.camera_manager import CameraManager

        out = json.dumps({"SPCameraDataType": [
            {"_name": "OBS Virtual Camera", "spcamera_unique-id": "7626645E-4425"},
            {"_name": "FaceTime HD Camera", "spcamera_unique-id": "0x1420000005ac8600"},
            {"_name": "USB Webcam", "spcamera_unique-id": "EAB7A68F-EC2B"},
        ]})
        with mock.patch("sensor.camera_manager.subprocess.run", return_value=SimpleNamespace(stdout=out)):
            names = CameraManager.get_macos_camera_names()
        # OpenCV sorts AVFoundation devices by uniqueID (cap_avfoundation_mac.mm)
        self.assertEqual(names, ["FaceTime HD Camera", "OBS Virtual Camera", "USB Webcam"])

    def test_missing_tool_gives_none(self):
        from sensor.camera_manager import CameraManager

        with mock.patch("sensor.camera_manager.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(CameraManager.get_macos_camera_names())


class TestMediaPipeGpuPolicy(unittest.TestCase):
    def test_metal_by_default_on_macos_only(self):
        from skalitz.engine import gpu_accelerator as ga

        with mock.patch.object(ga.sys, "platform", "darwin"):
            self.assertTrue(ga.wants_mediapipe_gpu_delegate({}))
            self.assertFalse(ga.wants_mediapipe_gpu_delegate({"macos_gpu_delegate": False}))
        with mock.patch.object(ga.sys, "platform", "win32"):
            self.assertFalse(ga.wants_mediapipe_gpu_delegate({}))
            self.assertTrue(ga.wants_mediapipe_gpu_delegate({"gpu_acceleration_enabled": True}))


class TestHeadlessWithoutPreviewThread(unittest.TestCase):
    def test_sessions_run_headless_where_opencv_windows_need_the_main_thread(self):
        from sensor import tracking_session as ts

        with mock.patch.object(ps, "CAPABILITIES", MAC_CAPS), \
                mock.patch.object(ts, "run_ds4_tracking_session", return_value=True) as ds4, \
                mock.patch.object(ts, "run_phone_controller_session", return_value=True) as phone:
            ts.run_tracking_session({"camera_mode": "ds4"})
            ts.run_tracking_session({"camera_mode": "phone_ctrl"})
        self.assertTrue(ds4.call_args.kwargs["headless"])
        self.assertTrue(phone.call_args.kwargs["headless"])


class TestPosixSingleInstance(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "flock lock is the macOS / Linux path")
    def test_second_process_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, **{ps.DATA_DIR_ENV: d})
            code = (
                "import sys; sys.path.insert(0, %r)\n"
                "from sensor import single_instance as si\n"
                "print(si.acquire_single_instance(wait_s=0))\n"
            ) % str(REPO)
            with mock.patch.dict(os.environ, {ps.DATA_DIR_ENV: d}):
                from sensor import single_instance as si

                self.assertTrue(si.acquire_single_instance(wait_s=0))
                try:
                    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                         timeout=60).stdout.strip()
                    self.assertEqual(out.splitlines()[-1], "False")
                finally:
                    si.release_single_instance()
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                 timeout=60).stdout.strip()
            self.assertEqual(out.splitlines()[-1], "True", "the lock must be free once released")


class TestStopButtonWithoutPreviewWindow(unittest.TestCase):
    def test_menu_button_stops_tracking_when_there_is_no_preview_window(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        from ui import LegacySensorGUI
        from ui.mixins import camera_handlers

        win = LegacySensorGUI(auto_discover=False)
        try:
            with mock.patch.object(camera_handlers, "_PLATFORM_CAPS", MAC_CAPS), \
                    mock.patch.object(ps, "CAPABILITIES", MAC_CAPS), \
                    mock.patch.object(win.controller, "stop_tracking") as m_stop:
                win.controller.session.is_tracking_active = True
                win._update_start_button_state()
                self.assertEqual(win.btn_start.text(), "STOP TRACKING")
                self.assertTrue(win.btn_start.isEnabled())
                win._start_tracking()
                m_stop.assert_called_once()
        finally:
            win.controller.session.is_tracking_active = False
            win._quit_requested = True
            win.controller.cleanup()
            win.close()


if __name__ == "__main__":
    unittest.main()
