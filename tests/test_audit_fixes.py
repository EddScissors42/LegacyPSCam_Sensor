"""
Regression tests for critical P0/P1 audit fixes across Tracking, WinUSB/Hardware,
Phone WebApp/Infra, Qt 6 UI, and native C++ DLLs.
"""
from __future__ import annotations

import ast
import ctypes
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestAuditRegressionFixes(unittest.TestCase):
    """Verifies every P0 and P1 bug fixed during the comprehensive codebase audit."""

    def test_ds4_session_has_no_undefined_bridge_name(self):
        """P0: run_ds4_tracking_session must not reference undefined `bridge` in finally."""
        src = (PROJECT_ROOT / "sensor" / "tracking_session.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn_node = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "run_ds4_tracking_session"
        )
        loaded_names = {
            n.id for n in ast.walk(fn_node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        self.assertNotIn("bridge", loaded_names)
        self.assertIn("psmove_bridge", loaded_names)

    def test_winusb_uses_last_error_and_validates_generic_guid(self):
        """P0: WinUsbApi uses use_last_error=True and rejects non-WinUSB USB paths."""
        from sensor.ps4_backend.winusb_bindings import WinUsbApi, is_interface_winusb_bound

        api = WinUsbApi()
        if os.name == "nt":
            self.assertTrue(bool(api.kernel32._FuncPtr._flags_ & ctypes._FUNCFLAG_USE_LASTERROR))
            self.assertTrue(bool(api.winusb._FuncPtr._flags_ & ctypes._FUNCFLAG_USE_LASTERROR))
            self.assertIsInstance(api.get_last_error(), int)
        # Non-existent / malformed USB device interface path must never report WinUSB-bound
        self.assertFalse(is_interface_winusb_bound(r"\\?\USB#VID_05A9&PID_058B#NONEXISTENT_INST#{a5dcbf10-6530-11d2-901f-00c04fb951ed}"))
        self.assertFalse(is_interface_winusb_bound(""))

    def test_spec_preserves_apache_notice_and_includes_body_cache(self):
        """P0: PyInstaller spec must not strip Apache-2.0 NOTICE files and must list sensor.body_cache."""
        spec_text = (PROJECT_ROOT / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertNotIn("'licenses/notice'", spec_text)
        self.assertIn("'sensor.body_cache'", spec_text)

    def test_adaptive_smoother_confirms_two_frame_coherent_punch(self):
        """P1: 1-frame spike stays capped at 6 m/s, while a coherent 2nd-frame punch unlocks 7 m/s."""
        from sensor.pose_filters import AdaptiveSmoother

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        pose0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
        pose0[8] = (0.20, 1.45, 2.0, 0.95)
        pose0[9] = (0.20, 1.25, 2.0, 0.95)
        pose0[10] = (0.20, 1.10, 2.0, 0.95)
        pose0[11] = (0.20, 1.00, 2.0, 0.95)
        s.apply(pose0, dt=dt)

        # Frame 1: fast upward punch at 6.5 m/s -> >6.0 m/s unconfirmed gate -> clamped to 6.0 m/s & flagged
        pose1 = list(pose0)
        pose1[11] = (0.20, 1.00 + 6.5 * dt, 2.0, 0.95)
        s.apply(pose1, dt=dt)
        self.assertIn(11, s._kinematic_spike_joints)
        self.assertIn(11, s._spike_probe_vel)

        # Frame 2: continues coherently upward at 6.5 m/s from clamped prev_raw_joints[11]
        # (between 6.0 m/s unconfirmed and 7.0 m/s confirmed) -> MUST unlock 7.0 m/s and NOT flag as spike!
        pose2 = list(pose1)
        pose2[11] = (0.20, s.prev_raw_joints[11][1] + 6.5 * dt, 2.0, 0.95)
        s.apply(pose2, dt=dt)
        self.assertNotIn(11, s._kinematic_spike_joints)

    def test_multiplayer_swap_kinematics_swaps_body_cache(self):
        """P1: Post-separation swap audit must also swap per-player SessionBodyCache."""
        from sensor.player_slot import PlayerSlotState
        from sensor.player_reid import MultiPlayerAssociator

        slot_a = PlayerSlotState(0)
        slot_b = PlayerSlotState(1)
        bc_a_orig = slot_a.body_cache
        bc_b_orig = slot_b.body_cache
        MultiPlayerAssociator._swap_slot_kinematics(slot_a, slot_b)
        self.assertIs(slot_a.body_cache, bc_b_orig)
        self.assertIs(slot_b.body_cache, bc_a_orig)

    def test_dancer_identity_lock_bounds_max_jump_and_handles_nan_hist(self):
        """P1: DancerIdentityLock must keep max_jump bounded and survive NaN histograms."""
        from sensor.person_lock import DancerIdentityLock

        lock = DancerIdentityLock(cfg={
            "person_lock_enabled": True,
            "dancer_lock_enabled": True,
            "dancer_lock_max_jump_norm": 0.28,
        })
        lock.is_locked = True
        lock.locked_cx = 0.20
        lock.locked_cy = 0.50
        lock.locked_sh_w = 0.16
        # NaN histogram simulates degenerate compareHist output; must fall back to 0.0 (not bypass!)
        lock.ref_hist = np.full((12, 8), np.nan, dtype=np.float32)

        class _LM:
            def __init__(self, x, y, v=0.95):
                self.x, self.y, self.z, self.visibility, self.presence = x, y, 0.0, v, v

        def _make_lms(cx):
            lms = [_LM(cx, 0.50)] * 33
            lms[11] = _LM(cx - 0.08, 0.40)
            lms[12] = _LM(cx + 0.08, 0.40)
            lms[23] = _LM(cx - 0.07, 0.65)
            lms[24] = _LM(cx + 0.07, 0.65)
            return lms

        # Saturated colored bystander torso (orange BGR) so cand_hist is populated
        frame = np.full((240, 320, 3), (20, 140, 240), dtype=np.uint8)
        # Bystander at x=0.80 (dx=0.60) must be rejected across 8 consecutive frames (not accepted at frame 4-5)
        for _ in range(8):
            accepted = lock.validate_candidate(frame, _make_lms(0.80), dt=1.0 / 30.0)
            self.assertFalse(accepted)

    def test_stereo_identity_skips_remap_lut_and_avoids_half_pixel_bias(self):
        """P1: StereoCalibrator avoids 16 MB LUT on identity and triangulate_sparse_joints avoids +-0.5px bias."""
        from sensor.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        eng.calibrator.update_resolution(640, 400)
        # Lazy LUTs must stay unallocated until explicitly accessed
        self.assertIsNone(eng.calibrator._map_l_x)
        self.assertIsNone(eng.calibrator._map_r_x)

        # Build textured stereo pair with exact integer disparity = 20 px
        rng = np.random.default_rng(42)
        base = rng.integers(30, 225, size=(400, 640), dtype=np.uint8)
        left_img = np.zeros_like(base)
        right_img = base.copy()
        disp_true = 20
        left_img[:, disp_true:] = right_img[:, :-disp_true]
        left_bgr = cv2.cvtColor(left_img, cv2.COLOR_GRAY2BGR)
        right_bgr = cv2.cvtColor(right_img, cv2.COLOR_GRAY2BGR)

        # Pass fractional coordinate u_p_f = 300.49 (rounds to 300): disparity must still equal 20.0 px, not 19.51
        res = eng.triangulate_sparse_joints(left_bgr, right_bgr, {2: (300.49, 200.49, 0.95)}, primary_eye="right")
        self.assertIn(2, res)
        expected_z = (eng.calibrator.fx * eng.baseline_m) / float(disp_true)
        self.assertLess(abs(res[2][2] - expected_z), 0.03)

    def test_ds4_known_target_rejects_generic_substring_collisions(self):
        """P1: is_known_ds4_target must not match arbitrary HID paths containing '0001'/'1000'."""
        from sensor.ds4_controller import is_known_ds4_target

        self.assertFalse(is_known_ds4_target(r"\\?\hid#vid_046d&pid_c52b&mi_00#7&0f0d1000&0&0001#{4d1e55b2}"))
        self.assertTrue(is_known_ds4_target(r"\\?\hid#vid_054c&pid_09cc&col01#..."))

    def test_model_manager_rejects_truncated_pk_header_file(self):
        """P1: validate_model_file must reject a truncated file starting with PK\\x03\\x04 (not a valid ZIP)."""
        from sensor.model_manager import ModelManager, MODEL_SPECS

        with tempfile.TemporaryDirectory() as td:
            bad_task = Path(td) / "pose_landmarker_lite.task"
            min_sz = int(MODEL_SPECS["lite"]["min_size_bytes"])
            # Valid PK\x03\x04 prefix and >= min_size_bytes, but missing ZIP central directory
            bad_task.write_bytes(b"PK\x03\x04" + b"\x00" * (min_sz + 1024))
            self.assertFalse(ModelManager.validate_model_file(bad_task, "lite", strict_hash=False))

    def test_telemetry_benchmark_parses_28_col_session_logger_csv(self):
        """P1: telemetry_benchmark.parse_telemetry_csv must read SessionLogger's 28-column CSV."""
        from sensor.session_logger import TELEMETRY_CSV_HEADER
        from sensor.telemetry_benchmark import parse_telemetry_csv

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session_telemetry.csv"
            rows = [TELEMETRY_CSV_HEADER]
            for i in range(150):
                ts = 1_700_000_000_000 + i * 20
                ax = 0.2 * math.sin(i * 0.2)
                ay = 1.0 + 0.5 * math.cos(i * 0.2)
                az = 0.1
                rows.append(
                    f"{ts},{i*0.02:.4f},ds4,TestSong,0,1,{ax:.4f},{ay:.4f},{az:.4f},1.25,"
                    f"0.1,1.1,2.0,0.2,1.4,2.0,0.2,1.2,2.0,0.2,1.0,2.0,20,60.0,60.0,PERFECT,,\n"
                )
            p.write_text("".join(rows), encoding="utf-8")
            parsed = parse_telemetry_csv(p)
            self.assertEqual(parsed["source"], "ds4")
            self.assertEqual(parsed["map_name"], "TestSong")
            self.assertEqual(parsed["sample_count"], 150)
            self.assertGreater(parsed["peak_g"], 1.3)

    def test_phone_camera_jpeg_dimension_validator(self):
        """P1: PhoneCameraServer._validate_jpeg_dimensions blocks oversized SOF headers."""
        from sensor.phone_camera import PhoneCameraServer

        # Valid encoded 64x48 JPEG
        img = np.zeros((48, 64, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        self.assertTrue(PhoneCameraServer._validate_jpeg_dimensions(enc.tobytes()))

        # Synthetic SOF0 bomb claiming 16000x16000 pixels
        sof_bomb = b"\xFF\xD8\xFF\xC0" + struct.pack(">HBHHB", 11, 8, 16000, 16000, 3) + b"\x00" * 16
        self.assertFalse(PhoneCameraServer._validate_jpeg_dimensions(sof_bomb))

    def test_cli_version_does_not_overwrite_existing_session_log(self):
        """P1: `python main.py --version` must not initialize or rotate logs/session.log."""
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "LegacyPSCam_Sensor" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            sentinel = "SENTINEL_LOG_DO_NOT_ROTATE\n"
            (log_dir / "session.log").write_text(sentinel, encoding="utf-8")

            env = os.environ.copy()
            env["APPDATA"] = td
            proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "main.py"), "--version"],
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual((log_dir / "session.log").read_text(encoding="utf-8"), sentinel)
            self.assertFalse((log_dir / "session_previous.log").exists())

    def test_ui_preparing_state_and_camera_refresh_return_bool(self):
        """P1: _update_start_button_state preserves PREPARING DEVICE and refresh_cameras_async returns bool."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.controllers.camera_controller import CameraController
        from ui.mixins.camera_handlers import UICameraHandlersMixin

        _app = QApplication.instance() or QApplication([])

        cc = CameraController()
        cc._is_refreshing_cams = True
        self.assertFalse(cc.refresh_cameras_async())

        class _DummyBtn:
            def __init__(self):
                self.text = ""
                self.enabled = True
                self.tooltip = ""
            def setText(self, t): self.text = t
            def setEnabled(self, e): self.enabled = e
            def setCursor(self, _c): pass
            def setToolTip(self, tip): self.tooltip = tip

        class _DummyWin(UICameraHandlersMixin):
            def __init__(self):
                self.btn_start = _DummyBtn()
                self.is_tracking_active = False
                self._is_preparing_tracking = True
                self.cfg = {"camera_mode": "pscam"}

        w = _DummyWin()
        w._update_start_button_state()
        self.assertEqual(w.btn_start.text, "PREPARING DEVICE...")
        self.assertFalse(w.btn_start.enabled)

    def test_legacy10_x64_query_interface_rejects_unknown_iid(self):
        """P0 C++: Recompiled Legacy10_x64.dll QueryInterface returns S_OK for IUnknown and E_NOINTERFACE otherwise."""
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("64-bit Windows only")
        dll_path = PROJECT_ROOT / "tools" / "Legacy10_x64.dll"
        if not dll_path.is_file():
            self.skipTest("Legacy10_x64.dll not present")

        script = (
            "import ctypes, uuid\n"
            f"dll = ctypes.WinDLL(r'{dll_path}')\n"
            "dll.NuiCreateSensorByIndex.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]\n"
            "dll.NuiCreateSensorByIndex.restype = ctypes.c_long\n"
            "p_sensor = ctypes.c_void_p()\n"
            "assert dll.NuiCreateSensorByIndex(0, ctypes.byref(p_sensor)) == 0\n"
            "vtbl = ctypes.cast(ctypes.cast(p_sensor, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))\n"
            "QI = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vtbl[0])\n"
            "iunk = uuid.UUID('00000000-0000-0000-C000-000000000046').bytes_le\n"
            "bogus = uuid.UUID('11111111-2222-3333-4444-555555555555').bytes_le\n"
            "out = ctypes.c_void_p()\n"
            "assert QI(p_sensor, ctypes.create_string_buffer(iunk, 16), ctypes.byref(out)) == 0\n"
            "hr_bad = QI(p_sensor, ctypes.create_string_buffer(bogus, 16), ctypes.byref(out))\n"
            "assert (hr_bad & 0xFFFFFFFF) == 0x80004002, hex(hr_bad & 0xFFFFFFFF)\n"
            "print('QI_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("QI_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
