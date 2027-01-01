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
        src = (PROJECT_ROOT / "sensor" / "controller_sessions.py").read_text(encoding="utf-8")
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
        spec_text = (PROJECT_ROOT / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertNotIn("'licenses/notice'", spec_text)
        self.assertIn("'skalitz.kinematics.body_cache'", spec_text)

    def test_adaptive_smoother_confirms_two_frame_coherent_punch(self):
        """P1: 1-frame spike stays capped at 6 m/s, while a coherent 2nd-frame punch unlocks 7 m/s."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        dt = 1.0 / 30.0
        pose0 = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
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
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.vision.player_reid import MultiPlayerAssociator

        slot_a = PlayerSlotState(0)
        slot_b = PlayerSlotState(1)
        bc_a_orig = slot_a.body_cache
        bc_b_orig = slot_b.body_cache
        MultiPlayerAssociator._swap_slot_kinematics(slot_a, slot_b)
        self.assertIs(slot_a.body_cache, bc_b_orig)
        self.assertIs(slot_b.body_cache, bc_a_orig)

    def test_dancer_identity_lock_bounds_max_jump_and_handles_nan_hist(self):
        """P1: DancerIdentityLock must keep max_jump bounded and survive NaN histograms."""
        from skalitz.vision.person_lock import DancerIdentityLock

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
        from skalitz.vision.stereo_matcher import StereoDepthEngine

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
        from pose_backends.mediapipe.model_manager import ModelManager, MODEL_SPECS

        with tempfile.TemporaryDirectory() as td:
            bad_task = Path(td) / "pose_landmarker_full.task"
            min_sz = int(MODEL_SPECS["full"]["min_size_bytes"])
            # Valid PK\x03\x04 prefix and >= min_size_bytes, but missing ZIP central directory
            bad_task.write_bytes(b"PK\x03\x04" + b"\x00" * (min_sz + 1024))
            self.assertFalse(ModelManager.validate_model_file(bad_task, "full", strict_hash=False))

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

    def test_legacy_lab_stillness_rigidity_and_light_move_z_flip_suppression(self):
        """Legacy Lab energy stability: resting jitter & 1-frame monocular Z flips never burst into red MALUS."""
        import math
        import random
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        def _measure_accels(positions, dt_sec=1.0 / 32.0):
            s = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92, speed_threshold=0.15)
            outs = []
            for x, y, z in positions:
                pose = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
                pose[8] = (0.20, 1.55, 1.90, 0.95)
                pose[9] = (x + 0.05, y + 0.30, z + 0.05, 0.95)
                pose[10] = (x + 0.01, y + 0.08, z + 0.01, 0.95)
                pose[11] = (x, y, z, 0.95)
                outs.append(s.apply(pose, dt=dt_sec)[11][:3])
            a3s, axys, azs = [], [], []
            pv = None
            for i in range(1, len(outs)):
                v = tuple((outs[i][c] - outs[i - 1][c]) / dt_sec for c in range(3))
                if pv is not None:
                    ax, ay, az = ((v[c] - pv[c]) / dt_sec / 9.81 for c in range(3))
                    a3s.append(math.sqrt(ax * ax + ay * ay + az * az))
                    axys.append(math.hypot(ax, ay))
                    azs.append(abs(az))
                pv = v
            return a3s, axys, azs

        random.seed(42)
        dt = 1.0 / 32.0
        # 1) Stationary hand with MediaPipe Lite tremor + 3 sudden -10.5cm 1-frame Z pops
        pos_still = [
            (
                0.25 + random.gauss(0, 0.006),
                1.00 + random.gauss(0, 0.006),
                1.80 + random.gauss(0, 0.012) + (-0.105 if k in (60, 120, 180) else 0.0),
            )
            for k in range(220)
        ]
        a3_s, axy_s, az_s = _measure_accels(pos_still, dt)
        a3_s_sorted = sorted(a3_s)
        self.assertLess(a3_s_sorted[int(len(a3_s_sorted) * 0.95)], 1.2, f"Resting p95 too high: {a3_s_sorted[int(len(a3_s_sorted) * 0.95)]:.2f}g")
        self.assertLess(max(a3_s), 3.6, f"Resting Z-pop leaked too high: {max(a3_s):.2f}g")
        self.assertLess(max(axy_s), 1.5, f"Resting XY tremor leaked too high: {max(axy_s):.2f}g")

        # 2) Light movement (~0.55 m/s) + real-world -10.6cm monocular Z-flip must stay below 7.2g MALUS
        pos_light = [
            (
                0.25 + 0.14 * math.sin(2.0 * math.pi * 0.6 * k * dt) + random.gauss(0, 0.006),
                1.00 + 0.10 * math.cos(2.0 * math.pi * 0.6 * k * dt) + random.gauss(0, 0.006),
                1.80 + random.gauss(0, 0.012) + (-0.106 if k in (70, 140, 210) else 0.0),
            )
            for k in range(250)
        ]
        a3_l, axy_l, _az_l = _measure_accels(pos_light, dt)
        a3_l_sorted = sorted(a3_l)
        self.assertLess(a3_l_sorted[int(len(a3_l_sorted) * 0.95)], 2.0, f"Light-move p95 too high: {a3_l_sorted[int(len(a3_l_sorted) * 0.95)]:.2f}g")
        self.assertLess(max(a3_l), 7.2, f"Light-move Z-flip entered red MALUS: {max(a3_l):.2f}g")
        self.assertLess(max(axy_l), 2.5, f"Light-move XY spiked unexpectedly: {max(axy_l):.2f}g")

    def test_empty_room_anti_object_acquisition_gate_and_temporal_confirmation(self):
        """Empty-room acquisition gate rejects bedsheets, spinning fans & non-human masks while locking real humans."""
        from types import SimpleNamespace
        from skalitz.vision.player_reid import is_plausible_human_dancer, explain_plausibility_rejection
        from skalitz.engine.player_slot import PlayerSlotState

        def _make_lm(sh_cx=0.50, sh_cy=0.32, sh_w=0.18, vis_face=0.92, vis_body=0.92, bbox_h=0.55):
            lms = [SimpleNamespace(x=sh_cx, y=sh_cy + 0.15, z=0.0, visibility=0.10, presence=0.10) for _ in range(33)]
            # Face / head above shoulders
            for fi, dx, dy in ((0, 0.0, -0.10), (2, -0.02, -0.12), (5, 0.02, -0.12), (7, -0.04, -0.10), (8, 0.04, -0.10)):
                lms[fi] = SimpleNamespace(x=sh_cx + dx, y=sh_cy + dy, z=0.0, visibility=vis_face, presence=vis_face)
            # Shoulders, elbows, wrists, hips, knees, ankles
            half = sh_w * 0.5
            hip_y = sh_cy + bbox_h * 0.45
            knee_y = sh_cy + bbox_h * 0.72
            ank_y = sh_cy + bbox_h * 0.95
            coords = {
                11: (sh_cx - half, sh_cy), 12: (sh_cx + half, sh_cy),
                13: (sh_cx - half * 1.15, sh_cy + bbox_h * 0.22), 14: (sh_cx + half * 1.15, sh_cy + bbox_h * 0.22),
                15: (sh_cx - half * 1.10, sh_cy + bbox_h * 0.40), 16: (sh_cx + half * 1.10, sh_cy + bbox_h * 0.40),
                19: (sh_cx - half * 1.10, sh_cy + bbox_h * 0.44), 20: (sh_cx + half * 1.10, sh_cy + bbox_h * 0.44),
                21: (sh_cx - half * 1.05, sh_cy + bbox_h * 0.44), 22: (sh_cx + half * 1.05, sh_cy + bbox_h * 0.44),
                23: (sh_cx - half * 0.65, hip_y), 24: (sh_cx + half * 0.65, hip_y),
                25: (sh_cx - half * 0.65, knee_y), 26: (sh_cx + half * 0.65, knee_y),
                27: (sh_cx - half * 0.65, ank_y), 28: (sh_cx + half * 0.65, ank_y),
                31: (sh_cx - half * 0.65, ank_y + 0.03), 32: (sh_cx + half * 0.65, ank_y + 0.03),
            }
            for idx, (lx, ly) in coords.items():
                lms[idx] = SimpleNamespace(x=lx, y=ly, z=0.0, visibility=vis_body, presence=vis_body)
            return lms

        # 1) Small/narrow spinning fan artifact rejected during acquisition
        fan_lm = _make_lm(sh_w=0.03, bbox_h=0.16, vis_face=0.30, vis_body=0.65)
        ok_fan, _ = is_plausible_human_dancer(fan_lm, w=1280, h=800, acquiring=True)
        self.assertFalse(ok_fan)

        # 1b) Tall narrow pedestal-fan / vertical fabric fold artifact (sh_w=0.064, bh=0.65 -> stick ratio 0.098)
        tall_fan_lm = _make_lm(sh_w=0.064, bbox_h=0.65, vis_face=0.85, vis_body=0.85)
        ok_tall_fan, _ = is_plausible_human_dancer(tall_fan_lm, w=1280, h=800, acquiring=True)
        self.assertFalse(ok_tall_fan)
        self.assertIn("acq_stick_ratio", explain_plausibility_rejection(tall_fan_lm, w=1280, h=800, acquiring=True))

        # 2) Headless wrinkled bedsheet hallucination rejected during acquisition
        sheet_lm = _make_lm(sh_w=0.12, bbox_h=0.30, vis_face=0.08, vis_body=0.72)
        ok_sheet, _ = is_plausible_human_dancer(sheet_lm, w=1280, h=800, acquiring=True)
        self.assertFalse(ok_sheet)
        self.assertIn("acq_no_head", explain_plausibility_rejection(sheet_lm, w=1280, h=800, acquiring=True))

        # 3) Neural segmentation cross-check rejects non-human pixels while passing human torso mask
        human_lm = _make_lm(sh_w=0.18, bbox_h=0.55, vis_face=0.92, vis_body=0.92)
        empty_seg = np.zeros((160, 256), dtype=np.float32)
        ok_non_human, _ = is_plausible_human_dancer(human_lm, w=1280, h=800, acquiring=True, seg_mask_obj=empty_seg)
        self.assertFalse(ok_non_human)
        self.assertIn("non_human_seg", explain_plausibility_rejection(human_lm, w=1280, h=800, acquiring=True, seg_mask_obj=empty_seg))

        human_seg = np.full((160, 256), 0.88, dtype=np.float32)
        ok_human, _ = is_plausible_human_dancer(human_lm, w=1280, h=800, acquiring=True, seg_mask_obj=human_seg)
        self.assertTrue(ok_human)

        # 4) 4-frame temporal entry confirmation in PlayerSlotState rejects erratic jumping hallucinations
        #    and cleanly acquires a stable human entering the room on frame 4.
        slot = PlayerSlotState(slot_index=0, cfg={"entry_confirm_frames": 4, "single_person_lock": False})
        frame_bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
        dummy_2d = lambda _lm, _w, _h: {}
        dummy_mask = lambda *_a, **_kw: np.zeros((240, 320), dtype=np.uint8)
        human_seg_mp = SimpleNamespace(numpy_view=lambda: human_seg)

        # Erratic fan-like detections jumping 0.25 across frame each tick never acquire
        for k in range(6):
            cx = 0.25 if (k % 2 == 0) else 0.72
            lm = _make_lm(sh_cx=cx, sh_cy=0.35)
            pf = slot.process_detection(
                world_lm=lm, norm_lm=lm, seg_mask_obj=human_seg_mp, frame_bgr=frame_bgr,
                frame_left=None, stereo_engine=None, stereo_mode="disabled",
                extract_joints_2d_fn=dummy_2d, build_body_mask_fn=dummy_mask,
                dt_infer=1.0 / 30.0, w=640, h=480, enforce_single_person_gate=True,
            )
            self.assertIsNone(pf, f"Erratic jumping hallucination must not lock on tick {k}")

        # Stable human walking in locks cleanly on the 4th consecutive coherent frame
        stable_lm = _make_lm(sh_cx=0.50, sh_cy=0.32)
        for k in range(3):
            pf = slot.process_detection(
                world_lm=stable_lm, norm_lm=stable_lm, seg_mask_obj=human_seg_mp, frame_bgr=frame_bgr,
                frame_left=None, stereo_engine=None, stereo_mode="disabled",
                extract_joints_2d_fn=dummy_2d, build_body_mask_fn=dummy_mask,
                dt_infer=1.0 / 30.0, w=640, h=480, enforce_single_person_gate=True,
            )
            self.assertIsNone(pf, f"Should wait for 4th confirmation frame (tick {k})")

        pf4 = slot.process_detection(
            world_lm=stable_lm, norm_lm=stable_lm, seg_mask_obj=human_seg_mp, frame_bgr=frame_bgr,
            frame_left=None, stereo_engine=None, stereo_mode="disabled",
            extract_joints_2d_fn=dummy_2d, build_body_mask_fn=dummy_mask,
            dt_infer=1.0 / 30.0, w=640, h=480, enforce_single_person_gate=True,
        )
        self.assertIsNotNone(pf4)
        self.assertTrue(pf4.tracked)
        self.assertTrue(slot.is_currently_tracked)

    def test_arm_anti_entanglement_xy_z_split_parallel_gradual_and_clean_claps(self):
        """Arm entanglement guard catches XY-collapsed Z-split, parallel forearms & gradual drift while preserving claps/X-cross."""
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        dt = 1.0 / 30.0

        def _base_pose():
            p = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
            p[4] = (-0.18, 1.45, 2.00, 0.95)   # ShoulderLeft
            p[5] = (-0.26, 1.18, 2.12, 0.85)   # ElbowLeft (cleanly behind/left)
            p[6] = (-0.22, 1.06, 2.18, 0.85)   # WristLeft
            p[7] = (-0.20, 1.00, 2.19, 0.85)   # HandLeft
            p[8] = (0.18, 1.45, 2.00, 0.95)    # ShoulderRight
            p[9] = (0.22, 1.24, 1.88, 0.95)    # ElbowRight (front)
            p[10] = (0.14, 1.22, 1.76, 0.95)   # WristRight (front)
            p[11] = (0.11, 1.21, 1.70, 0.95)   # HandRight (front)
            return p

        # 1) Camera-plane XY overlap with fabricated 28cm Z separation (el_sep_3d=0.29m > 0.26m!)
        s1 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        p0 = _base_pose()
        s1.apply(p0, dt=dt)
        p_xy_collapse = list(p0)
        p_xy_collapse[5] = (0.18, 1.23, 2.16, 0.86)  # Glued in XY onto Right elbow, +28cm Z behind
        p_xy_collapse[6] = (0.12, 1.21, 2.04, 0.86)  # Glued in XY onto Right wrist, +28cm Z behind
        p_xy_collapse[7] = (0.09, 1.20, 1.98, 0.86)
        out1 = s1.apply(p_xy_collapse, dt=dt)
        self.assertLess(out1[6][0], -0.10, f"XY-collapsed Z-split left arm leaked onto right arm: x={out1[6][0]:.3f}")
        self.assertLessEqual(out1[6][3], 0.30)
        self.assertGreater(out1[10][0], 0.08)

        # 2) Parallel-forearm fusion (wrists close in XY & pointing same direction, fooled 0.85 conf)
        s2 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        s2.apply(p0, dt=dt)
        p_par = list(p0)
        p_par[5] = (-0.01, 1.24, 2.08, 0.85)  # el_sep_xy = 0.23m (< 0.28m)
        p_par[6] = (0.02, 1.12, 2.02, 0.85)   # forearm pointing down-right
        p_par[7] = (0.03, 1.06, 2.00, 0.85)
        p_par[9] = (0.22, 1.24, 1.88, 0.95)
        p_par[10] = (0.14, 1.12, 1.78, 0.95)  # wr_sep_xy = 0.12m, nearly parallel downward!
        p_par[11] = (0.12, 1.06, 1.74, 0.95)
        out2 = s2.apply(p_par, dt=dt)
        self.assertLess(out2[6][0], -0.10, f"Parallel-forearm fusion not anchored: x={out2[6][0]:.3f}")
        self.assertLessEqual(out2[6][3], 0.30)

        # 3) Gradual multi-frame drift with low conf (never triggers single-frame jump threshold)
        #    Must recall cached clean arm offset in BOTH 3D and 2D preview!
        s3 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        px0 = [(320, 240, 0.95) for _ in range(25)]
        px0[4], px0[5], px0[6], px0[7] = (380, 160, 0.95), (415, 225, 0.85), (405, 275, 0.85), (400, 295, 0.85)
        px0[8], px0[9], px0[10], px0[11] = (260, 160, 0.95), (250, 220, 0.95), (275, 230, 0.95), (285, 235, 0.95)
        s3.apply(p0, dt=dt)
        s3.apply_pixel(px0, frame_w=640, frame_h=480, dt=dt)
        # Drift Left wrist gradually across 4 frames toward Right wrist with dropping confidence
        out3 = None
        out3_px = None
        for step_x, step_px, c in ((-0.10, 360, 0.65), (-0.01, 325, 0.55), (0.05, 295, 0.48), (0.10, 280, 0.42)):
            pd = list(p0)
            pd[5] = (step_x - 0.04, 1.22, 2.08, c)
            pd[6] = (step_x, 1.20, 2.02, c)
            pd[7] = (step_x + 0.01, 1.18, 2.00, c)
            out3 = s3.apply(pd, dt=dt)
            pxd = list(px0)
            pxd[5] = (step_px + 10, 222, c)
            pxd[6] = (step_px, 228, c)
            pxd[7] = (step_px - 5, 234, c)
            out3_px = s3.apply_pixel(pxd, frame_w=640, frame_h=480, dt=dt)
        self.assertLess(out3[6][0], -0.05, f"Gradual drift arm must snap back to clean left anchor: x={out3[6][0]:.3f}")
        self.assertLessEqual(out3[6][3], 0.30)
        self.assertGreater(out3_px[6][0], 340, f"2D preview must recall clean left anchor, not drifted overlap: px={out3_px[6][0]}")

        # 4) Legitimate X-cross in front of chest (elbows separated 48cm, forearms opposite directions) must NOT lock
        s4 = AdaptiveSmoother(base_alpha=0.75, alpha_fast=0.92)
        p_pre_x = list(p0)
        p_pre_x[5], p_pre_x[6], p_pre_x[7] = (-0.24, 1.20, 1.82, 0.92), (-0.06, 1.30, 1.76, 0.92), (-0.02, 1.32, 1.75, 0.92)
        p_pre_x[9], p_pre_x[10], p_pre_x[11] = (0.24, 1.20, 1.82, 0.92), (0.06, 1.30, 1.76, 0.92), (0.02, 1.32, 1.75, 0.92)
        s4.apply(p_pre_x, dt=dt)
        p_xcross = list(p_pre_x)
        p_xcross[6], p_xcross[7] = (0.04, 1.32, 1.75, 0.92), (0.08, 1.35, 1.74, 0.92)
        p_xcross[10], p_xcross[11] = (-0.04, 1.32, 1.75, 0.92), (-0.08, 1.35, 1.74, 0.92)
        out4 = s4.apply(p_xcross, dt=dt)
        self.assertIsNone(s4._entangled_arm, "Legitimate X-cross must NOT trigger arm entanglement")
        self.assertGreaterEqual(out4[6][3], 0.90, "Legitimate X-cross must NOT be flagged as entangled")
        self.assertGreaterEqual(out4[10][3], 0.90)

    def test_arm_raise_gesture_auto_disabled_when_legacy_lab_running(self):
        """Arm-raise ENTER gesture is auto-suppressed when Legacy Lab runs and stays active for Legacy 2018."""
        from skalitz.vision.gesture_detector import ArmRaiseGestureDetector
        from sensor.gesture_win32 import LEGACY_LAB_PROCESS_NAMES

        self.assertIn("legacy lab.exe", LEGACY_LAB_PROCESS_NAMES)
        self.assertIn("legacylab_offline.exe", LEGACY_LAB_PROCESS_NAMES)
        self.assertNotIn("legacy.exe", LEGACY_LAB_PROCESS_NAMES)
        self.assertNotIn("legacylab-launcher.exe", LEGACY_LAB_PROCESS_NAMES)

        lab_running = [True]
        det = ArmRaiseGestureDetector(
            enabled=True,
            hold_seconds=1.0,
            cooldown_seconds=1.5,
            dispatch_keystroke=False,
            auto_disable_on_legacy_lab=True,
            legacy_lab_check_interval=0.25,
            legacy_lab_checker=lambda: lab_running[0],
        )

        # Synthetic 25-joint 2D pose with Right hand raised high above head
        raised_px = [(320.0, 260.0, 0.95) for _ in range(25)]
        raised_px[3] = (320.0, 140.0, 0.95)   # Head
        raised_px[4] = (360.0, 190.0, 0.95)   # ShoulderLeft
        raised_px[8] = (280.0, 190.0, 0.95)   # ShoulderRight
        raised_px[10] = (275.0, 120.0, 0.95)  # WristRight raised
        raised_px[11] = (275.0, 90.0, 0.95)   # HandRight above head

        # While Legacy Lab is running, holding arm up for >2s must never hold or trigger
        for t in (10.0, 10.5, 11.2, 12.5):
            info = det.update(raised_px, is_tracked=True, now=t)
            self.assertFalse(info["enabled"])
            self.assertTrue(info["suppressed_by_legacy_lab"])
            self.assertFalse(info["holding"])
            self.assertFalse(info["triggered"])

        # Once Legacy Lab closes (Legacy 2018 active), arm-raise gesture works normally again
        lab_running[0] = False
        info0 = det.update(raised_px, is_tracked=True, now=13.0)
        self.assertTrue(info0["enabled"])
        self.assertFalse(info0["suppressed_by_legacy_lab"])
        info1 = det.update(raised_px, is_tracked=True, now=14.1)
        self.assertTrue(info1["triggered"])

        # Strict Legacy 2018 foreground whitelist: NEVER triggers into PowerShell/other apps
        from sensor.gesture_win32 import LEGACY_2018_PROCESS_NAMES

        self.assertIn("legacy.exe", LEGACY_2018_PROCESS_NAMES)
        self.assertNotIn("powershell.exe", LEGACY_2018_PROCESS_NAMES)
        self.assertNotIn("legacy lab.exe", LEGACY_2018_PROCESS_NAMES)
        fg_2018 = [False]
        det_fg = ArmRaiseGestureDetector(
            enabled=True,
            hold_seconds=1.0,
            cooldown_seconds=1.5,
            dispatch_keystroke=False,
            require_legacy_2018_foreground=True,
            foreground_check_interval=0.1,
            foreground_checker=lambda: fg_2018[0],
        )
        for t in (20.0, 20.6, 21.5):
            info_bg = det_fg.update(raised_px, is_tracked=True, now=t)
            self.assertFalse(info_bg["triggered"])
            self.assertTrue(info_bg.get("suppressed_by_foreground"))
        fg_2018[0] = True
        det_fg.update(raised_px, is_tracked=True, now=22.0)
        info_ok = det_fg.update(raised_px, is_tracked=True, now=23.2)
        self.assertTrue(info_ok["triggered"])

    def test_tracking_ui_canvas_is_independent_of_camera_resolution_and_orientation(self):
        """Preview UI renders on an independent window-aspect canvas; video is letterboxed, never stretched."""
        import numpy as np
        from skalitz.overlay import (
            TrackingOverlay,
            compute_letterbox_rect,
            compute_ui_canvas_size,
        )
        from sensor.tracking_session import fit_window_size

        # Window fits camera aspect directly (no black borders by default), even when phone rotates
        self.assertEqual(fit_window_size(1280, 800), (1280, 800))
        self.assertEqual(fit_window_size(640, 480), (640, 480))
        self.assertEqual(fit_window_size(480, 640), (480, 640))
        self.assertEqual(fit_window_size(1920, 1080), (1280, 720))

        # Canvas follows the window aspect, not the camera
        cw, ch = compute_ui_canvas_size(1600, 900)
        self.assertAlmostEqual(cw / ch, 16 / 9, delta=0.02)
        pw, ph = compute_ui_canvas_size(500, 900)  # portrait window
        self.assertLess(pw, ph)
        dw, dh = compute_ui_canvas_size(0, 0)
        self.assertEqual((dw, dh), (1120, 630))

        # Letterbox preserves camera aspect for PS4 (16:10), webcam (4:3) and portrait phone (9:16)
        for src in ((1280, 800), (640, 480), (480, 640), (720, 1280)):
            vx, vy, vw, vh = compute_letterbox_rect(src[0], src[1], 1120, 630)
            self.assertAlmostEqual(vw / vh, src[0] / src[1], delta=0.02)
            self.assertLessEqual(vw, 1120)
            self.assertLessEqual(vh, 630)
            self.assertEqual(vx, (1120 - vw) // 2)

        # Composition maps joints/gesture hand 1:1 onto the fitted video rect
        overlay = TrackingOverlay()
        video = np.full((480, 640, 3), 90, dtype=np.uint8)  # 4:3 webcam frame
        joints = [(320.0, 240.0, 0.9)] * 25
        canvas, rect, mapped, g = overlay.compose_video_on_canvas(
            video, 1120, 630, players_px=[joints], src_size=(640, 480),
            gesture_info={"hand_pos": (320, 240)}, gesture_src_size=(640, 480),
        )
        self.assertEqual(canvas.shape, (630, 1120, 3))
        vx, vy, vw, vh = rect
        self.assertEqual(mapped[0][0][:2], (vx + vw // 2, vy + vh // 2))
        self.assertEqual(g["hand_pos"], (vx + vw // 2, vy + vh // 2))
        self.assertGreater(vx, 0)  # pillarboxed
        self.assertEqual(int(canvas[10, 10, 0]), 14)  # matte slate margin

    def test_update_checker_stable_releases_semver_and_url_safety(self):
        """Update checker compares semver, accepts only stable official GitHub releases, and fails silently offline."""
        import http.server
        import json
        import threading
        from sensor.update_checker import (
            ALLOWED_RELEASE_URL_PREFIX,
            check_latest_release,
            is_allowed_release_url,
            is_newer_version,
            parse_latest_release_payload,
            parse_version_tuple,
        )

        self.assertEqual(parse_version_tuple("v0.12.1 (Alpha)"), (0, 12, 1))
        self.assertTrue(is_newer_version("v0.13.0", "0.12.1"))
        self.assertTrue(is_newer_version("v0.12.2", "0.12.1"))
        self.assertFalse(is_newer_version("v0.12.1", "0.12.1"))
        self.assertFalse(is_newer_version("v0.12.0", "0.12.1"))
        self.assertFalse(is_newer_version("v0.12", "0.12.0"))

        official_url = f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v0.13.0"
        self.assertTrue(is_allowed_release_url(official_url))
        self.assertFalse(is_allowed_release_url("https://evil.example.com/releases/tag/v0.13.0"))
        self.assertFalse(is_allowed_release_url("javascript:alert(1)"))

        # Drafts and pre-releases must be ignored (stable releases only)
        self.assertIsNone(parse_latest_release_payload(
            {"tag_name": "v0.13.0", "html_url": official_url, "draft": True, "prerelease": False},
            "0.12.1",
        ))
        self.assertIsNone(parse_latest_release_payload(
            {"tag_name": "v0.13.0", "html_url": official_url, "draft": False, "prerelease": True},
            "0.12.1",
        ))
        # Untrusted html_url must be rejected
        self.assertIsNone(parse_latest_release_payload(
            {"tag_name": "v0.13.0", "html_url": "https://other.example/v0.13.0", "draft": False, "prerelease": False},
            "0.12.1",
        ))

        # Local mock HTTP server simulating GitHub /releases/latest
        payload_bytes = json.dumps({
            "tag_name": "v0.13.0",
            "name": "Legacy PSCam Sensor v0.13.0",
            "html_url": official_url,
            "draft": False,
            "prerelease": False,
        }).encode("utf-8")

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload_bytes)
            def log_message(self, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            info = check_latest_release("0.12.1", timeout_s=2.0, api_url=f"http://127.0.0.1:{port}/latest")
            self.assertIsNotNone(info)
            self.assertTrue(info.available)
            self.assertEqual(info.tag_name, "v0.13.0")
            self.assertEqual(info.release_url, official_url)

            same = check_latest_release("0.13.0", timeout_s=2.0, api_url=f"http://127.0.0.1:{port}/latest")
            self.assertIsNotNone(same)
            self.assertFalse(same.available)
        finally:
            srv.shutdown()
            srv.server_close()

        # Offline / unreachable URL fails silently with None
        self.assertIsNone(check_latest_release("0.12.1", timeout_s=0.5, api_url="http://127.0.0.1:1/unreachable"))

    def test_qt_ui_credits_removed_and_footer_update_button(self):
        """Sidebar has no legacy credits; footer update pill starts hidden and appears on update_available signal."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QLabel
        from sensor.update_checker import ALLOWED_RELEASE_URL_PREFIX, UpdateInfo
        from ui.gui_qt import LegacySensorQtGUI

        app = QApplication.instance() or QApplication([])
        win = LegacySensorQtGUI(auto_discover=False)
        try:
            # 1) Legacy credits removed from main shell (sidebar + tabs); credits live exclusively on credits_page
            main_labels = [lbl.text() for lbl in win.main_shell.findChildren(QLabel)]
            for text in main_labels:
                self.assertNotIn("itsvexor", text.lower(), f"Legacy credit still present in main shell: {text}")
                self.assertNotIn("made by edd", text.lower(), f"Legacy credit still present in main shell: {text}")

            # 2) Update pill starts hidden beside version label
            self.assertTrue(win.btn_update_available.isHidden())

            # 3) Emitting update_available reveals the button with tag and validated GitHub URL
            release_url = f"{ALLOWED_RELEASE_URL_PREFIX}releases/tag/v0.13.0"
            info = UpdateInfo(
                available=True,
                latest_version="0.13.0",
                tag_name="v0.13.0",
                release_url=release_url,
                release_name="v0.13.0",
            )
            win.controller.update_available.emit(info)
            app.processEvents()
            self.assertFalse(win.btn_update_available.isHidden())
            self.assertEqual(win.btn_update_available.text(), "Update v0.13.0")
            self.assertEqual(win._pending_update_url, release_url)

            # Controller rejects untrusted URLs
            self.assertFalse(win.controller.open_release_url("https://untrusted.example.com/fake"))
        finally:
            win.close()
            win.deleteLater()
            app.processEvents()

    def test_phone_camera_ping_pong_keeps_websocket_alive_and_zero_copy_jpeg(self):
        """Regression: PhoneCameraServer JSON ping returns pong without disconnecting & decodes burst JPEGs cleanly."""
        import json
        import socket
        import ssl
        import time
        from sensor.phone_camera import PhoneCameraServer

        srv = PhoneCameraServer(port=0)
        self.assertTrue(srv.start(port=0, bind_host="127.0.0.1"))
        try:
            port = srv.actual_port
            tok = srv.session_token
            client_ctx = ssl.create_default_context()
            client_ctx.check_hostname = False
            client_ctx.verify_mode = ssl.CERT_NONE

            def recv_ws_frame(s):
                h2 = b""
                while len(h2) < 2:
                    c = s.recv(2 - len(h2))
                    if not c:
                        raise EOFError("WebSocket closed prematurely")
                    h2 += c
                op = h2[0] & 0x0F
                ln = h2[1] & 0x7F
                if ln == 126:
                    ln = struct.unpack("!H", s.recv(2))[0]
                elif ln == 127:
                    ln = struct.unpack("!Q", s.recv(8))[0]
                body = b""
                while len(body) < ln:
                    c = s.recv(ln - len(body))
                    if not c:
                        raise EOFError("Truncated WebSocket payload")
                    body += c
                return op, body

            def send_masked(s, opcode: int, data: bytes):
                mk = b"\x37\xFA\x21\x3D"
                ln = len(data)
                if ln < 126:
                    hdr = struct.pack("!BB", 0x80 | opcode, 0x80 | ln)
                elif ln < 65536:
                    hdr = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, ln)
                else:
                    hdr = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, ln)
                masked = bytes(b ^ mk[i % 4] for i, b in enumerate(data))
                s.sendall(hdr + mk + masked)

            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as raw_s:
                with client_ctx.wrap_socket(raw_s, server_hostname="127.0.0.1") as wss:
                    wss.settimeout(3.0)
                    hs = (
                        f"GET /ws?t={tok} HTTP/1.1\r\n"
                        "Host: 127.0.0.1\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n"
                    )
                    wss.sendall(hs.encode("ascii"))
                    resp = wss.recv(1024)
                    self.assertIn(b"101 Switching Protocols", resp)

                    # 1. Initial config push
                    op0, body0 = recv_ws_frame(wss)
                    self.assertEqual(op0, 0x01)
                    cfg0 = json.loads(body0.decode("utf-8"))
                    self.assertEqual(cfg0.get("type"), "config")

                    # 2. JSON ping with ts_ms (exact format sent by mobile_webapp.html) must reply pong and NOT crash
                    send_masked(wss, 0x01, json.dumps({"type": "ping", "ts_ms": 123456789}).encode("utf-8"))
                    op1, body1 = recv_ws_frame(wss)
                    self.assertEqual(op1, 0x01)
                    pong1 = json.loads(body1.decode("utf-8"))
                    self.assertEqual(pong1.get("type"), "pong")
                    self.assertEqual(pong1.get("ts_ms"), 123456789)
                    self.assertEqual(pong1.get("ts"), 123456789)
                    self.assertTrue(srv.is_client_connected)

                    # 3. Second ping using legacy `ts` key also succeeds
                    send_masked(wss, 0x01, json.dumps({"type": "ping", "ts": 987654321}).encode("utf-8"))
                    op2, body2 = recv_ws_frame(wss)
                    self.assertEqual(op2, 0x01)
                    pong2 = json.loads(body2.decode("utf-8"))
                    self.assertEqual(pong2.get("type"), "pong")
                    self.assertEqual(pong2.get("ts"), 987654321)

                    # 4. configure_stream with unchanged values must NOT spam redundant config frames
                    srv.configure_stream(
                        width=srv.target_w,
                        height=srv.target_h,
                        fps=srv.target_fps,
                        streaming_active=srv.streaming_active,
                    )
                    wss.settimeout(0.25)
                    with self.assertRaises((socket.timeout, TimeoutError)):
                        wss.recv(16)
                    wss.settimeout(3.0)

                    # 5. Burst of 12 masked JPEG frames decodes smoothly with zero-copy validation
                    img = np.full((240, 320, 3), (30, 140, 210), dtype=np.uint8)
                    ok_enc, enc_arr = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                    self.assertTrue(ok_enc)
                    # Direct zero-copy ndarray & memoryview validation
                    self.assertTrue(PhoneCameraServer._validate_jpeg_dimensions(enc_arr.ravel()))
                    self.assertTrue(PhoneCameraServer._validate_jpeg_dimensions(memoryview(enc_arr.ravel())))
                    jpeg_bytes = enc_arr.tobytes()
                    for _ in range(12):
                        send_masked(wss, 0x02, jpeg_bytes)
                    deadline = time.time() + 2.0
                    while srv.frame_seq < 12 and time.time() < deadline:
                        time.sleep(0.01)
                    self.assertGreaterEqual(srv.frame_seq, 12)
                    self.assertTrue(srv.is_client_connected)
        finally:
            srv.stop()

    def test_phone_camera_webapp_fps_and_occlusion_fixes(self):
        """Regression: mobile_webapp.html avoids 12 FPS HAL lock, rVFC aliasing, and OLED occlusion throttle."""
        html_path = PROJECT_ROOT / "assets" / "webapp" / "mobile_webapp.html"
        html = html_path.read_text(encoding="utf-8")
        # OLED eco video stays above #oledOverlay so Chromium Occlusion Tracker never throttles rVFC
        self.assertIn("z-index: 10000 !important;", html)
        # Never lock Android Camera2 HAL to 12 FPS in standby
        self.assertNotIn("frameRate: { ideal: 12", html)
        # No tight (targetInterval - 2) software gate causing 30->15 FPS beat-frequency aliasing
        self.assertNotIn("(targetInterval - 2)", html)
        # Fast OffscreenCanvas JPEG path, pong handling, and hardware FPS auto-recovery
        self.assertIn("OffscreenCanvas", html)
        self.assertIn('msg.type === "pong"', html)
        self.assertIn("camFpsRecoveredOnce", html)

    def test_phone_camera_qr_bar_fits_default_window_without_copy_url(self):
        """UI: Copy URL button removed; compact IP selector keeps Firewall & Refresh QR buttons inside default window."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QComboBox
        import webapp.server as web_mod
        from ui.gui_qt import LegacySensorQtGUI

        app = QApplication.instance() or QApplication([])
        win = LegacySensorQtGUI(auto_discover=False)
        # Picking an IP starts the webapp singleton on the Qt thread: give it an ephemeral port, never the fixed 8445
        test_srv = web_mod.PhoneWebAppServer(port=0)
        try:
            self.assertFalse(hasattr(win, "btn_copy_phone_url"))
            self.assertEqual(
                win.cb_phone_cam_ip.sizeAdjustPolicy(),
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
            )
            with (
                mock.patch.object(web_mod, "_GLOBAL_PHONE_WEBAPP_SERVER", test_srv),
                mock.patch.object(win.controller.devices, "start_phone_cam_server_async"),
            ):
                # Simulate a very long Windows adapter name in the IP selector
                win.cb_phone_cam_ip.addItem(
                    "192.168.192.1 — Realtek PCIe GbE Family Controller (Hyper-V Virtual Switch) — LAN",
                    "192.168.192.1",
                )
                win.show()
                # persist=False: a saved phone_cam mode would make the next windows of the run start that server
                win._set_mode("phone_cam", animate=False, persist=False)
                app.processEvents()

            card_right = win.phone_cam_qr_card.rect().right()
            fw_right = win.btn_phone_firewall.geometry().right()
            ref_right = win.btn_refresh_phone_qr.geometry().right()
            self.assertLessEqual(fw_right, card_right, "Firewall button overflowed QR card")
            self.assertLessEqual(ref_right, card_right, "Refresh QR button overflowed QR card")
        finally:
            test_srv.stop()
            win.close()
            win.deleteLater()
            app.processEvents()

    def test_ps4_ui_eye_selector_removed_and_fast_shutter_uvc_control(self):
        """UI: PS4 eye selector removed (Right Eye fixed); PS4UsbDevice sends CT_AE_PRIORITY_CONTROL=0."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI
        from sensor.ps4_backend.usb_device import PS4UsbDevice
        from sensor.ps4_backend.constants import (
            CT_AE_MODE_CONTROL,
            CT_AE_PRIORITY_CONTROL,
            AE_PRIORITY_CONSTANT_FPS,
            PU_POWER_LINE_FREQUENCY_CONTROL,
            PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL,
        )

        # 1) UI check: eye selector block removed cleanly
        app = QApplication.instance() or QApplication([])
        win = LegacySensorQtGUI(auto_discover=False)
        try:
            self.assertFalse(hasattr(win, "cb_ps4_eye"))
            self.assertFalse(hasattr(win, "block_ps_eye"))
            self.assertFalse(hasattr(win, "_on_ps4_eye_changed"))
        finally:
            win.close()
            win.deleteLater()
            app.processEvents()

        # 2) UVC ISP Fast-Shutter control check (with mocked control transfer)
        dev = PS4UsbDevice()
        sent = []
        dev._uvc_set_vc_control = lambda sel, ent, payload: (sent.append((sel, ent, payload)), True)[1]
        res = dev.apply_default_isp_controls(fast_shutter=True)
        self.assertTrue(res["ae_mode"])
        self.assertTrue(res["ae_priority_fast_shutter"])
        self.assertTrue(res["powerline_60hz"])
        self.assertTrue(res["awb"])
        self.assertIn((CT_AE_MODE_CONTROL, dev.ct_entity_id, bytes([0x02])), sent)
        self.assertIn((CT_AE_PRIORITY_CONTROL, dev.ct_entity_id, bytes([AE_PRIORITY_CONSTANT_FPS])), sent)
        self.assertIn((PU_POWER_LINE_FREQUENCY_CONTROL, dev.pu_entity_id, bytes([2])), sent)
        self.assertIn((PU_WHITE_BALANCE_TEMPERATURE_AUTO_CONTROL, dev.pu_entity_id, bytes([1])), sent)

    def test_pose_tracker_none_frame_returns_valid_multiposeframe(self):
        """Phase 1: PoseTracker.process_frame_multi(None) must return MultiPoseFrame without TypeError."""
        from skalitz.engine.tracker import PoseTracker
        from skalitz.engine.player_slot import MultiPoseFrame

        tracker = PoseTracker.__new__(PoseTracker)
        res = tracker.process_frame_multi(None)
        self.assertIsInstance(res, MultiPoseFrame)
        self.assertEqual(res.tracked_mask, 0)
        self.assertEqual(res.players, [])
        self.assertIsNone(res.player_index_mask)

    def test_reid_swap_slot_kinematics_swaps_wrist_flow_and_ik(self):
        """Phase 1: _swap_slot_kinematics must swap wrist_flow, arm_ik, leg offsets and stereo cache."""
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.vision.player_reid import MultiPlayerAssociator

        s1 = PlayerSlotState(slot_index=0, cfg={})
        s2 = PlayerSlotState(slot_index=1, cfg={})
        wf1, wf2 = s1.wrist_flow, s2.wrist_flow
        ik1, ik2 = s1.arm_ik, s2.arm_ik
        s1._last_leg_offsets = {"a": 1}
        s2._last_leg_offsets = {"b": 2}
        s1._stereo_tick = 11
        s2._stereo_tick = 22
        m1 = np.zeros((10, 10), dtype=np.uint8)
        m2 = np.ones((10, 10), dtype=np.uint8)
        s1._cached_stereo_bg_mask = m1
        s2._cached_stereo_bg_mask = m2

        MultiPlayerAssociator._swap_slot_kinematics(s1, s2)
        self.assertIs(s1.wrist_flow, wf2)
        self.assertIs(s2.wrist_flow, wf1)
        self.assertIs(s1.arm_ik, ik2)
        self.assertIs(s2.arm_ik, ik1)
        self.assertEqual(s1._last_leg_offsets, {"b": 2})
        self.assertEqual(s2._last_leg_offsets, {"a": 1})
        self.assertEqual(s1._stereo_tick, 22)
        self.assertEqual(s2._stereo_tick, 11)
        self.assertIs(s1._cached_stereo_bg_mask, m2)
        self.assertIs(s2._cached_stereo_bg_mask, m1)

    def test_repo_config_json_matches_default_config(self):
        """Phase 1: Repository template config.json must stay synchronized with DEFAULT_CONFIG."""
        import json
        from sensor.config_manager import DEFAULT_CONFIG

        cfg_path = Path(__file__).resolve().parent.parent / "config.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in ("pose_model", "segmentation_mode", "tracking_tuning_version", "tracking_preset"):
            self.assertEqual(data.get(key), DEFAULT_CONFIG[key], f"config.json drifted on key '{key}'")

    def test_config_manager_sanitizes_corrupt_types_and_preserves_cli_overrides(self):
        """Phase 1+2: ConfigManager sanitizes invalid types, handles concurrent saves, and keeps CLI overrides transient."""
        import json
        import tempfile
        import threading
        from sensor.config_manager import ConfigManager, DEFAULT_CONFIG

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            p.write_text(
                json.dumps(
                    {
                        "camera_mode": "pscam",
                        "max_players": "not_an_int",
                        "camera_orientation": "90deg",
                        "ds4_sensitivity": "bad",
                        "phone_cam_port": -50,
                        "tracking_tuning_version": 5,
                    }
                ),
                encoding="utf-8",
            )
            cm = ConfigManager(config_path=p)
            self.assertEqual(cm.config["max_players"], DEFAULT_CONFIG["max_players"])
            self.assertEqual(cm.config["camera_orientation"], DEFAULT_CONFIG["camera_orientation"])
            self.assertEqual(cm.config["ds4_sensitivity"], DEFAULT_CONFIG["ds4_sensitivity"])
            self.assertEqual(cm.config["phone_cam_port"], 0)

            # Transient CLI overrides must be active in memory but NOT overwrite persisted config.json
            cm.apply_cli_overrides({"camera_mode": "webcam", "camera_index": 3})
            self.assertEqual(cm.config["camera_mode"], "webcam")
            self.assertTrue(cm.save())
            saved = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(saved["camera_mode"], "pscam")

            # Concurrent saves from multiple threads must all succeed without PermissionError
            errors = []
            def _saver():
                for _ in range(10):
                    if not cm.save():
                        errors.append("save_failed")
            threads = [threading.Thread(target=_saver) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

    def test_balanced_preset_not_escalated_to_high_on_restart(self):
        """Phase 1: Opening GUI with Balanced + Full AI must NOT escalate tracking_preset to High."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI

        app = QApplication.instance() or QApplication([])
        win = LegacySensorQtGUI(
            auto_discover=False,
            cli_overrides={"tracking_preset": "balanced", "pose_model": "full"},
        )
        try:
            self.assertEqual(win.current_calib_preset, "balanced")
            self.assertEqual(win.cfg.get("tracking_preset"), "balanced")
            self.assertEqual(win.cfg.get("pose_model"), "full")
            self.assertEqual(win.cfg.get("segmentation_mode"), "fast")
        finally:
            win.close()
            win.deleteLater()
            app.processEvents()

    def test_phone_camera_jpeg_validator_rejects_missing_sof(self):
        """Phase 1: _validate_jpeg_dimensions must reject JPEGs lacking a valid SOF marker (decompression bomb guard)."""
        from sensor.phone_camera import PhoneCameraServer

        # Valid SOI (FF D8) + SOS (FF DA) without any SOF0..SOF15 marker
        craft_no_sof = b"\xff\xd8\xff\xe0\x00\x06JFIF\xff\xda\x00\x04\x00\x00\xff\xd9"
        self.assertFalse(PhoneCameraServer._validate_jpeg_dimensions(craft_no_sof))
        # Valid SOI + APP0 + EOI without SOF
        craft_eoi = b"\xff\xd8\xff\xe0\x00\x06JFIF\x00\x00\x00\x00\xff\xd9"
        self.assertFalse(PhoneCameraServer._validate_jpeg_dimensions(craft_eoi))

    def test_ps4_triple_buffer_supports_multiple_concurrent_readers(self):
        """Phase 2: PS4CameraBackend _slot_readers prevents _publish_raw_frame from overwriting any actively read slot."""
        from types import SimpleNamespace
        from sensor.ps4_backend.frame_streamer import PS4CameraBackend

        backend = PS4CameraBackend(auto_reconnect=False)
        geom = SimpleNamespace(frame_bytes=64)
        raw_a = np.full(64, 11, dtype=np.uint8)
        raw_b = np.full(64, 22, dtype=np.uint8)
        backend._publish_raw_frame(raw_a, geom, pts=1)
        latest = backend._latest_raw_slot
        self.assertIsNotNone(latest)

        # Simulate two concurrent readers holding two different slots
        other_slot = (latest + 1) % 3
        backend._slot_readers[latest] = 2
        backend._slot_readers[other_slot] = 1
        backend._publish_raw_frame(raw_b, geom, pts=2)
        # Writer must pick the third free slot and never touch either read-locked slot
        expected_free = ({0, 1, 2} - {latest, other_slot}).pop()
        self.assertEqual(backend._latest_raw_slot, expected_free)
        self.assertTrue(np.all(backend._raw_slots[latest] == 11))

    def test_legacy20_x64_query_interface_rejects_unknown_iid(self):
        """Phase 2: Legacy20_x64.dll QueryInterface must return E_NOINTERFACE for unknown IIDs (no COM type confusion)."""
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("64-bit Windows required")
        dll_path = Path(__file__).resolve().parent.parent / "tools" / "Legacy20_x64.dll"
        self.assertTrue(dll_path.exists())

        import subprocess, sys
        probe_code = (
            "import ctypes; "
            f"dll = ctypes.WinDLL(r'{dll_path}'); "
            "dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]; "
            "dll.GetDefaultKinectSensor.restype = ctypes.c_long; "
            "sensor_ptr = ctypes.c_void_p(); "
            "hr = dll.GetDefaultKinectSensor(ctypes.byref(sensor_ptr)); "
            "assert hr == 0 and sensor_ptr.value; "
            "vtable = ctypes.cast(ctypes.cast(sensor_ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p)); "
            "QI = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vtable[0]); "
            "bad_iid = (ctypes.c_ubyte * 16)(*range(1, 17)); "
            "out_ptr = ctypes.c_void_p(0x1234); "
            "hr_bad = QI(sensor_ptr, ctypes.byref(bad_iid), ctypes.byref(out_ptr)); "
            "assert (hr_bad & 0xFFFFFFFF) == 0x80004002, f'Expected E_NOINTERFACE, got {hr_bad:#x}'; "
            "assert out_ptr.value is None or out_ptr.value == 0; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, f"Probe failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK", proc.stdout)

    def test_legacy20_x64_exact_head_face_framing_and_25pct_zoom_out(self):
        """Native Durango face framing: MapCameraPointToColorSpace(Head) lands on exact skeleton head UV with +25% zoom-out box."""
        if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("64-bit Windows required")
        import json, subprocess, sys
        from sensor.kinect_shared_memory import KinectBody25SharedMemory, body25_from_joints

        from tests._real_ipc import real_ipc_channels

        dll_path = Path(__file__).resolve().parent.parent / "tools" / "Legacy20_x64.dll"
        ipc_env = self.enterContext(real_ipc_channels(self))   # the DLL reads the real channel names
        b25 = KinectBody25SharedMemory()
        try:
            joints25 = [(0.15, 1.00, 2.20, 1.0)] * 25
            joints25[3] = (0.15, 1.72, 2.20, 1.0)  # Head
            body = body25_from_joints(joints25)
            target_u, target_v = 0.37, 0.28
            self.assertTrue(b25.write_bodies([body, None], tracked=True, head_uv=(target_u, target_v)))

            probe = (
                "import ctypes, json\n"
                f"dll = ctypes.WinDLL(r'{dll_path}')\n"
                "def vcall(obj, idx, res, *args):\n"
                "    vt = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))\n"
                "    return ctypes.WINFUNCTYPE(res, ctypes.c_void_p, *args)(vt[idx])\n"
                "dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]\n"
                "dll.GetDefaultKinectSensor.restype = ctypes.c_long\n"
                "s = ctypes.c_void_p()\n"
                "assert dll.GetDefaultKinectSensor(ctypes.byref(s)) == 0\n"
                "assert vcall(s, 6, ctypes.c_long)(s) == 0\n"
                "bfs = ctypes.c_void_p(); bfr = ctypes.c_void_p(); bf = ctypes.c_void_p()\n"
                "assert vcall(s, 12, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(bfs)) == 0\n"
                "assert vcall(bfs, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfs, ctypes.byref(bfr)) == 0\n"
                "assert vcall(bfr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfr, ctypes.byref(bf)) == 0\n"
                "bodies = (ctypes.c_void_p * 6)()\n"
                "assert vcall(bf, 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(bf, 6, bodies) == 0\n"
                "class Joint(ctypes.Structure):\n"
                "    _fields_ = [('JointType', ctypes.c_int32), ('X', ctypes.c_float), ('Y', ctypes.c_float), ('Z', ctypes.c_float), ('TrackingState', ctypes.c_int32)]\n"
                "j_arr = (Joint * 25)()\n"
                "assert vcall(bodies[0], 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(Joint))(bodies[0], 25, j_arr) == 0\n"
                "class CameraSpacePoint(ctypes.Structure):\n"
                "    _fields_ = [('X', ctypes.c_float), ('Y', ctypes.c_float), ('Z', ctypes.c_float)]\n"
                "class ColorSpacePoint(ctypes.Structure):\n"
                "    _fields_ = [('X', ctypes.c_float), ('Y', ctypes.c_float)]\n"
                "cm = ctypes.c_void_p()\n"
                "assert vcall(s, 18, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(cm)) == 0\n"
                "clp = ColorSpacePoint(); clp_r = ColorSpacePoint(); clp_t = ColorSpacePoint()\n"
                "h = j_arr[3]\n"
                "assert vcall(cm, 7, ctypes.c_long, CameraSpacePoint, ctypes.POINTER(ColorSpacePoint))(cm, CameraSpacePoint(h.X, h.Y, h.Z), ctypes.byref(clp)) == 0\n"
                "assert vcall(cm, 7, ctypes.c_long, CameraSpacePoint, ctypes.POINTER(ColorSpacePoint))(cm, CameraSpacePoint(h.X + 0.20, h.Y, h.Z), ctypes.byref(clp_r)) == 0\n"
                "assert vcall(cm, 7, ctypes.c_long, CameraSpacePoint, ctypes.POINTER(ColorSpacePoint))(cm, CameraSpacePoint(h.X, h.Y + 0.20, h.Z), ctypes.byref(clp_t)) == 0\n"
                "print(json.dumps({'x': clp.X, 'y': clp.Y, 'dx': clp_r.X - clp.X, 'dy': clp.Y - clp_t.Y}))\n"
                "assert vcall(s, 7, ctypes.c_long)(s) == 0\n"
            )
            proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=15, env=ipc_env)
            self.assertEqual(proc.returncode, 0, f"Probe failed: {proc.stderr}\n{proc.stdout}")
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertAlmostEqual(res["x"], target_u * 1920.0, delta=0.5)
            self.assertAlmostEqual(res["y"], target_v * 1080.0, delta=0.5)
            # +37.5% zoom-out box (1.25 * 1.10): dx = (0.20 / 2.20) * (1081.37 * 1.375), dy = (0.20 / 2.20) * (900.0 * 1.375)
            self.assertAlmostEqual(res["dx"], (0.20 / 2.20) * (1081.37 * 1.375), delta=1.0)
            self.assertAlmostEqual(res["dy"], (0.20 / 2.20) * (900.00 * 1.375), delta=1.0)
        finally:
            b25.close()

    def test_calibration_module_reexports_and_scalar_precision(self):
        """Phase 3: sensor.calibration re-exports identically via pose_filters, is in .spec, and keeps float64."""
        import sensor
        import skalitz.kinematics.calibration as cal
        import skalitz.kinematics.pose_filters as pf

        for sym in (
            "SkeletonCalibrator",
            "CameraSpaceXTracker",
            "CameraSpaceYTracker",
            "apply_camera_space_translation",
            "apply_camera_space_y_translation",
            "apply_slot_snap",
        ):
            self.assertIs(getattr(pf, sym), getattr(cal, sym))
            self.assertIs(getattr(sensor, sym), getattr(cal, sym))
        self.assertFalse(hasattr(cal, "FaceFollowPTZ"))
        self.assertFalse(hasattr(pf, "FaceFollowPTZ"))
        self.assertFalse(hasattr(sensor, "FaceFollowPTZ"))

        spec_txt = (Path(__file__).resolve().parent.parent / "packaging" / "legacy_pscam_sensor.spec").read_text(encoding="utf-8")
        self.assertIn("'skalitz.kinematics.calibration'", spec_txt)

        # Scalar slot snap preserves full float64 precision (no float32 round-trip loss)
        precise_val = 0.123456789012
        joints = [(precise_val, 1.0, 2.2, 0.99)] * 25
        snapped = cal.apply_slot_snap(joints, {"slot_snap_enabled": True, "slot_snap_gain": 1.0, "slot_snap_deadzone": 0.06})
        self.assertAlmostEqual(snapped[0][0], precise_val, places=11)

    def test_session_logger_fast_csv_and_button_reset(self):
        """Phase 3: Fast CSV writer escapes commas/quotes properly and clears last_button_event after recording."""
        import csv
        import tempfile
        from sensor.session_logger import SessionLogger

        with tempfile.TemporaryDirectory() as td:
            sl = SessionLogger(logs_dir=Path(td))
            try:
                sl.start_telemetry_tracking(source="camera", song_name='Song, "Live"', coach_id=0)
                sl.last_button_event = "CROSS"
                sl.record_telemetry_sample(ts_ms=1000, source="camera", is_tracked=True, ax=0.1, ay=0.2, az=0.3)
                sl.record_telemetry_sample(ts_ms=1016, source="camera", is_tracked=True, ax=0.1, ay=0.2, az=0.3)
                sl.stop_telemetry_tracking()

                csv_path = Path(td) / "session_telemetry.csv"
                with open(csv_path, "r", encoding="utf-8", newline="") as f:
                    rows = list(csv.reader(f))
                self.assertGreaterEqual(len(rows), 3)
                btn_col = rows[0].index("controller_btn")
                self.assertEqual(rows[1][3], 'Song, "Live"')
                self.assertEqual(rows[1][btn_col], "CROSS")
                self.assertEqual(rows[2][btn_col], "", "last_button_event must not stick across subsequent samples")
            finally:
                sl.close()

    def test_stereo_engine_lazy_sgbm_init(self):
        """Phase 3: StereoDepthEngine initializes SGBM matchers lazily on first use."""
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        self.assertIsNone(eng._sgbm)
        self.assertIsNone(eng._sgbm_fast)
        self.assertIsNotNone(eng._get_sgbm_fast())
        self.assertIsNotNone(eng._sgbm_fast)

    def test_festive_holiday_season_window_boundaries(self):
        """Phase 3: Holiday sidebar theme is active strictly from Nov 30 through Jan 2 (inclusive)."""
        import datetime
        from ui.theme import is_festive_holiday_season

        self.assertFalse(is_festive_holiday_season(datetime.date(2026, 11, 29)))
        self.assertTrue(is_festive_holiday_season(datetime.date(2026, 11, 30)))
        self.assertTrue(is_festive_holiday_season(datetime.date(2026, 12, 25)))
        self.assertTrue(is_festive_holiday_season(datetime.date(2027, 1, 1)))
        self.assertTrue(is_festive_holiday_season(datetime.date(2027, 1, 2)))
        self.assertFalse(is_festive_holiday_season(datetime.date(2027, 1, 3)))
        self.assertFalse(is_festive_holiday_season(datetime.date(2026, 6, 15)))

    def test_telemetry_benchmark_underscore_song_names(self):
        """Phase 3: find_available_benchmarks supports song names containing underscores."""
        import tempfile
        from sensor.telemetry_benchmark import find_available_benchmarks

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "Rasputin_Gold_camera.csv").write_text("ts\n", encoding="utf-8")
            (p / "Rasputin_Gold_ds4.csv").write_text("ts\n", encoding="utf-8")
            benches = find_available_benchmarks(p)
            self.assertEqual(len(benches), 1)
            self.assertEqual(benches[0]["map_name"], "Rasputin_Gold")
            self.assertTrue(benches[0]["is_ready"])

    def test_ds4_psmove_legacy2018_full_face_and_menu_buttons(self):
        """Legacy 2018 PS Move mode maps all DS4 face/menu buttons without double-firing in Legacy Lab."""
        from sensor.psmove_shared_memory import (
            PSMOVE_BTN_CIRCLE,
            PSMOVE_BTN_CROSS,
            PSMOVE_BTN_MOVE,
            PSMOVE_BTN_PS,
            PSMOVE_BTN_SELECT,
            PSMOVE_BTN_SQUARE,
            PSMOVE_BTN_START,
            PSMOVE_BTN_TRIANGLE,
            PSMOVE_BTN_TRIGGER,
            buttons_dict_to_psmove_mask,
        )
        from sensor.ds4_controller import DS4Controller

        sample = {
            "cross": True,
            "circle": True,
            "triangle": True,
            "square": True,
            "share": True,
            "options": True,
            "ps": True,
            "r1": False,
            "r2": False,
        }
        # Default (Legacy Lab): face/menu buttons stay suppressed to prevent double-firing
        self.assertEqual(buttons_dict_to_psmove_mask(sample), 0)
        self.assertEqual(buttons_dict_to_psmove_mask(sample, include_menu_face_buttons=False), 0)

        # Legacy 2018 mode: all face/menu buttons (Cross/Move, Circle, Triangle, Square, Share, Options, PS) are forwarded
        mask_2018 = buttons_dict_to_psmove_mask(sample, include_menu_face_buttons=True)
        expected_2018 = (
            PSMOVE_BTN_CROSS
            | PSMOVE_BTN_MOVE
            | PSMOVE_BTN_CIRCLE
            | PSMOVE_BTN_TRIANGLE
            | PSMOVE_BTN_SQUARE
            | PSMOVE_BTN_SELECT
            | PSMOVE_BTN_START
            | PSMOVE_BTN_PS
        )
        self.assertEqual(mask_2018, expected_2018)

        # R1/R2 still combine cleanly in Legacy 2018 mode
        sample_with_r = dict(sample, r1=True, r2=True)
        mask_all = buttons_dict_to_psmove_mask(sample_with_r, include_menu_face_buttons=True)
        self.assertEqual(mask_all, expected_2018 | PSMOVE_BTN_TRIGGER)

        # DS4Controller toggle defaults to False and updates cleanly
        ctrl = DS4Controller()
        self.assertFalse(ctrl.psmove_legacy2018_buttons)
        ctrl.set_psmove_legacy2018_buttons(True)
        self.assertTrue(ctrl.psmove_legacy2018_buttons)
        ctrl.set_psmove_legacy2018_buttons(False)
        self.assertFalse(ctrl.psmove_legacy2018_buttons)


if __name__ == "__main__":
    unittest.main()
