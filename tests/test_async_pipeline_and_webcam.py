"""
Unit tests for:
1. Multi-core asynchronous tracking pipeline (`sensor/async_pipeline.py` & lock-isolated `KinectBridge`)
2. Webcam event-driven capture, FourCC negotiation, MSMF->DSHOW fallback & USB stall recovery
3. Native PS4 Camera WinUSB driver installer (INF hygiene, DSE/UAC handling, Zadig/wdi-simple fallback, Qt UI)
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tests._platform import windows_only

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeMultiRes:
    def __init__(self, tracked: bool = True):
        self.any_tracked = tracked
        self.tracked_mask = 1 if tracked else 0
        self.player_index_mask = np.full((240, 320), 1 if tracked else 0, dtype=np.uint8)
        self.players = []
        self.primary_player = None
        if tracked:
            p = mock.MagicMock()
            p.tracked = True
            p.kinect_joints = [(0.0, 0.0, 2.0, 1.0)] * 20
            p.body25 = None
            p.pixel_joints = [(320, 240, 0.9)] * 20
            p.pixel_hand_details = None
            p.is_calibrated = True
            p.calibration_tier = "full_body"
            self.players = [p, None]
            self.primary_player = p
        else:
            self.players = [None, None]


class TestAsyncMultiCorePipeline(unittest.TestCase):
    def test_compute_optimal_opencv_threads(self):
        from skalitz.engine.async_pipeline import compute_optimal_opencv_threads

        self.assertEqual(compute_optimal_opencv_threads(2), 2)
        self.assertEqual(compute_optimal_opencv_threads(4), 2)
        self.assertEqual(compute_optimal_opencv_threads(6), 3)
        self.assertEqual(compute_optimal_opencv_threads(7), 3)
        self.assertEqual(compute_optimal_opencv_threads(8), 4)
        self.assertEqual(compute_optimal_opencv_threads(16), 4)

    def test_kinect_bridge_split_locks_and_seqlock_parity(self):
        import struct
        from sensor.kinect_shared_memory import KinectBridge, HEADER_FMT, MAGIC

        bridge = KinectBridge()
        try:
            self.assertIsNot(bridge._pose_lock, bridge._image_lock)
            joints = [(0.1 * i, 0.2, 2.1, 0.95) for i in range(20)]
            bridge.write_pose_only([joints, None], tracked_mask=1)
            bridge.pose.mm.seek(0)
            p_magic, _ver, p_seq, p_tracked, _ts = struct.unpack(HEADER_FMT, bridge.pose.mm.read(struct.calcsize(HEADER_FMT)))
            self.assertEqual(p_magic, MAGIC)
            self.assertEqual(p_seq % 2, 0)
            self.assertEqual(p_tracked, 1)

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            mask = np.ones((240, 320), dtype=np.uint8)
            bridge.write_image_only(frame, mask, tracked=True, tracked_mask=1, is_player_index_mask=True)
            bridge.image.mm.seek(0)
            img_hdr_fmt = "<IIIIIIQ"
            i_magic, _iver, i_seq, i_tracked, _w, _h, _its = struct.unpack(
                img_hdr_fmt, bridge.image.mm.read(struct.calcsize(img_hdr_fmt))
            )
            self.assertEqual(i_magic, 0x31494D4A)
            self.assertEqual(i_seq % 2, 0)
            self.assertEqual(i_tracked, 1)

            # Verify precomputed_bgra fast-path preserves binary seqlock parity
            pre_bgra = np.full((480, 640, 4), 77, dtype=np.uint8)
            bridge.write_image_only(
                None,
                mask,
                tracked=True,
                tracked_mask=1,
                is_player_index_mask=True,
                precomputed_bgra=pre_bgra,
            )
            bridge.image.mm.seek(0)
            i_magic2, _, i_seq2, _, _, _, _ = struct.unpack(
                img_hdr_fmt, bridge.image.mm.read(struct.calcsize(img_hdr_fmt))
            )
            self.assertEqual(i_magic2, 0x31494D4A)
            self.assertEqual(i_seq2 % 2, 0)
            self.assertGreater(i_seq2, i_seq)
        finally:
            bridge.write_empty()
            bridge.close()

    def test_async_gpu_camera_worker_eco_cap_and_contention_guard(self):
        from skalitz.engine.async_pipeline import AsyncGPUCameraWorker

        mock_bgra = np.full((480, 640, 4), 50, dtype=np.uint8)
        sim_ms = {"val": 1.8}

        class _FakeGPUAccel:
            class caps:
                device_type = "iGPU"
                aux_cap_hz = 30

            aux_cache_hits = 0
            aux_cache_misses = 0
            aux_throttled_events = 0

            def prepare_ipc_bgra_opencl(self, frame_bgr, target_w=640, target_h=480, mirror=True):
                return mock_bgra, 100.0, sim_ms["val"]

        fake_gpu = _FakeGPUAccel()
        worker = AsyncGPUCameraWorker(fake_gpu, base_cap_hz=30, slow_threshold_ms=8.0)
        worker.start()
        try:
            # Before any frame -> cache miss
            self.assertIsNone(worker.consume_ready_bgra())
            self.assertEqual(worker.cache_misses, 1)

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            self.assertTrue(worker.submit(1, frame))
            # Immediate back-to-back submit must be rate-limited by 30 Hz Eco Cap
            self.assertFalse(worker.submit(2, frame))

            deadline = time.perf_counter() + 1.0
            while worker.jobs_completed < 1 and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertEqual(worker.jobs_completed, 1)

            got = worker.consume_ready_bgra()
            self.assertIsNotNone(got)
            self.assertEqual(got.shape, (480, 640, 4))
            self.assertEqual(worker.cache_hits, 1)

            # Induce 5 slow jobs (> 8.0 ms) to trigger Contention Guard (30 Hz -> 15 Hz)
            sim_ms["val"] = 12.5
            for i in range(5):
                worker._last_submit_ts = 0.0
                prev_jobs = worker.jobs_completed
                self.assertTrue(worker.submit(10 + i, frame))
                dl = time.perf_counter() + 1.0
                while worker.jobs_completed <= prev_jobs and time.perf_counter() < dl:
                    time.sleep(0.005)
            self.assertEqual(worker.active_cap_hz, 15)
            self.assertGreaterEqual(worker.throttled_events, 1)
        finally:
            worker.stop(timeout=1.5)
        self.assertIsNone(worker._thread)

    def test_async_bridge_image_worker_latest_only_and_stop(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker

        gate = threading.Event()
        calls = []

        class _SlowBridge:
            def write_image_only(self, frame_bgr, mask, **kwargs):
                calls.append((frame_bgr is not None, mask is not None, kwargs))
                gate.wait(timeout=0.3)

        worker = AsyncBridgeImageWorker(_SlowBridge())
        worker.start()
        try:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            mask = np.ones((240, 320), dtype=np.uint8)
            # First submit wakes worker and blocks inside write_image_only
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            time.sleep(0.03)
            # Burst 3 overwrites while first is busy -> at least 2 stale frames dropped (depth-1)
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            gate.set()
            deadline = time.perf_counter() + 1.0
            while worker.writes_completed < 2 and time.perf_counter() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(worker.writes_completed, 2)
            self.assertGreaterEqual(worker.dropped_stale, 2)
        finally:
            gate.set()
            worker.stop(timeout=1.5)
        self.assertIsNone(worker._thread)

    def test_async_pose_worker_decoupled_execution_and_recalibrate(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker, AsyncPoseWorker

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_counter = {"n": 0}
        wait_event = threading.Event()

        class _MockCam:
            last_read_capture_ts = 1.23

            def read(self, only_new=True):
                if frame_counter["n"] >= 3:
                    return False, None, 60.0
                frame_counter["n"] += 1
                return True, frame, 60.0

            def wait_for_new_frame(self, timeout=0.012):
                wait_event.wait(timeout=timeout)
                return False

        fake_tracker = mock.MagicMock()
        fake_tracker.stereo_mode = "disabled"
        fake_tracker.calibrator.is_calibrated = False
        fake_tracker.calibrator.calibration_tier = "none"
        fake_tracker.process_frame_multi.return_value = _FakeMultiRes(tracked=True)

        fake_bridge = mock.MagicMock()
        fake_gesture = mock.MagicMock()
        fake_gesture.update_multi.return_value = None
        fake_logger = mock.MagicMock()
        fake_gpu = mock.MagicMock()
        fake_gpu.active_backend = "cpu_disabled"
        fake_gpu.caps.neural_backend = "cpu_xnnpack"
        fake_gpu.last_preproc_ms = 0.2
        fake_gpu.last_infer_ms = 5.5
        fake_gpu.preproc_ms_ema = 0.2
        fake_gpu.infer_ms_ema = 5.5
        fake_gpu.frames_gpu = 0
        fake_gpu.frames_cpu = 3
        fake_gpu.fallback_count = 0

        img_worker = AsyncBridgeImageWorker(fake_bridge)
        img_worker.start()
        pose_worker = AsyncPoseWorker(
            camera=_MockCam(),
            tracker=fake_tracker,
            bridge=fake_bridge,
            image_worker=img_worker,
            gesture_detector=fake_gesture,
            session_logger=fake_logger,
            gpu_accel=fake_gpu,
        )
        pose_worker.request_recalibrate()
        pose_worker.start()
        try:
            deadline = time.perf_counter() + 2.0
            pkt = None
            while time.perf_counter() < deadline:
                pkt = pose_worker.get_latest_packet(-1)
                if pkt is not None and pkt.seq >= 3:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(pkt)
            self.assertEqual(pkt.seq, 3)
            self.assertIsNone(pose_worker.get_latest_packet(pkt.seq))
            self.assertTrue(pkt.is_tracked)
            self.assertEqual(pkt.fw, 640)
            self.assertEqual(pkt.fh, 480)
            self.assertEqual(fake_tracker.recalibrate.call_count, 1)
            self.assertEqual(fake_bridge.write_pose_only.call_count, 3)
            self.assertIsNone(pose_worker.last_error)
        finally:
            wait_event.set()
            pose_worker.stop(timeout=2.0)
            img_worker.stop(timeout=1.5)


class TestWebcamCaptureResilience(unittest.TestCase):
    def test_decode_fourcc_valid_and_invalid(self):
        from sensor.camera_capture import LatestFrameCamera

        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        yuy2 = cv2.VideoWriter_fourcc(*"YUY2")
        self.assertEqual(LatestFrameCamera._decode_fourcc(mjpg), "MJPG")
        self.assertEqual(LatestFrameCamera._decode_fourcc(yuy2), "YUY2")
        self.assertEqual(LatestFrameCamera._decode_fourcc(0), "UNKNOWN")
        self.assertEqual(LatestFrameCamera._decode_fourcc(-1), "UNKNOWN")

    def test_wait_for_new_frame_event_wakeup_and_release(self):
        from sensor.camera_capture import LatestFrameCamera

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        release_frame_gate = threading.Event()

        class _FakeCap:
            def __init__(self, idx, api=None):
                self._opened = True

            def isOpened(self):
                return self._opened

            def set(self, prop, val):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 320
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 240
                if prop == cv2.CAP_PROP_FPS:
                    return 30
                if prop == cv2.CAP_PROP_FOURCC:
                    return cv2.VideoWriter_fourcc(*"MJPG")
                return 0

            def read(self):
                if not release_frame_gate.wait(timeout=0.05):
                    return False, None
                return True, frame

            def release(self):
                self._opened = False

        with mock.patch("sensor.camera_capture.cv2.VideoCapture", side_effect=_FakeCap):
            cam = LatestFrameCamera(0, target_w=320, target_h=240, target_fps=30, is_pscam=False)
            try:
                # No frame yet -> short wait returns False
                self.assertFalse(cam.wait_for_new_frame(timeout=0.015))
                # Trigger frame production -> wait_for_new_frame wakes immediately
                release_frame_gate.set()
                self.assertTrue(cam.wait_for_new_frame(timeout=0.5))
                ret, got, _ = cam.read(only_new=True)
                self.assertTrue(ret)
                self.assertIsNotNone(got)
            finally:
                cam.release()
            # After release, wait_for_new_frame never blocks
            self.assertFalse(cam.wait_for_new_frame(timeout=0.05))

    def test_pose_tracker_30fps_adaptive_width_floor_and_thresholds(self):
        from skalitz.engine.tracker import PoseTracker

        pt = PoseTracker.__new__(PoseTracker)
        pt._adaptive_infer_enabled = True
        pt.max_players = 1
        pt._adaptive_tier_idx = 0
        pt._infer_ms_ema = None
        pt._slow_streak = 0
        pt._fast_streak = 0
        pt._target_fps = 30.0
        pt._source_width = 640

        # At 27 ms (well within 33.3ms 30 FPS budget), 30 FPS webcam must stay at 640px
        for _ in range(30):
            pt._update_adaptive_infer_width(27.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(pt._adaptive_tier_idx, 0)

        # Even under heavy load (38 ms), 640x480 webcam floors at tier 1 (480px), never 384/320px
        for _ in range(60):
            pt._update_adaptive_infer_width(38.0 * pt._ADAPTIVE_WIDTH_TIERS[pt._adaptive_tier_idx] / 640)
        self.assertEqual(pt._adaptive_tier_idx, 1)

        # PlayStation 4 Camera @ 60 FPS (Full AI): stays at 640px at 26ms (~38 FPS) and
        # floors at 384px (tier 2) under heavy load so ultra-wide hands never collapse to 320x200.
        pt_ps4 = PoseTracker.__new__(PoseTracker)
        pt_ps4.max_players = 1
        pt_ps4.cfg = {"camera_mode": "pscam"}
        pt_ps4._adaptive_infer_enabled = True
        pt_ps4._adaptive_tier_idx = 0
        pt_ps4._infer_ms_ema = None
        pt_ps4._slow_streak = 0
        pt_ps4._fast_streak = 0
        pt_ps4._target_fps = 60.0
        pt_ps4._source_width = 1280
        for _ in range(25):
            pt_ps4._update_adaptive_infer_width(26.0 * pt_ps4._ADAPTIVE_WIDTH_TIERS[pt_ps4._adaptive_tier_idx] / 640)
        self.assertEqual(pt_ps4._adaptive_tier_idx, 0)
        for _ in range(60):
            pt_ps4._update_adaptive_infer_width(42.0 * pt_ps4._ADAPTIVE_WIDTH_TIERS[pt_ps4._adaptive_tier_idx] / 640)
        self.assertEqual(pt_ps4._adaptive_tier_idx, 2)
        self.assertEqual(pt_ps4._ADAPTIVE_WIDTH_TIERS[pt_ps4._adaptive_tier_idx], 384)

    def test_adaptive_smoother_reacquire_soft_blend_suppresses_teleport(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother()
        pose_a = [(0.0, 0.0, 2.0, 0.9)] * 20
        pose_b = list(pose_a)
        pose_b[11] = (0.60, 0.50, 2.0, 0.9)  # 78 cm hand teleport after tracking drop

        out0 = sm.apply(pose_a, dt=1.0 / 30.0)
        self.assertAlmostEqual(out0[11][0], 0.0, places=3)

        # Soft reset (simulates tracking drop after coasting)
        sm.reset(preserve_reacquire=True)
        out_reacq = sm.apply(pose_b, dt=1.0 / 30.0)
        # First re-acquired frame must blend smoothly (35% of jump = 0.21m), NOT teleport 0.60m!
        self.assertLess(out_reacq[11][0], 0.30)
        self.assertGreater(out_reacq[11][0], 0.15)

        # Converges smoothly toward pose_b over ~120ms (6 frames)
        cur = out_reacq
        for _ in range(6):
            cur = sm.apply(pose_b, dt=1.0 / 30.0)
        self.assertGreater(cur[11][0], 0.45)

        # Standard reset clears re-acquisition memory completely
        sm.reset()
        out_hard = sm.apply(pose_a, dt=1.0 / 30.0)
        self.assertAlmostEqual(out_hard[11][0], 0.0, places=3)

    @windows_only("Media Foundation -> DirectShow fallback")
    def test_msmf_no_first_frame_falls_back_to_dshow_and_stall_recovers(self):
        from sensor.camera_capture import LatestFrameCamera

        good_frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        opened_apis = []
        stall_mode = {"active": False}

        class _ScriptedCap:
            def __init__(self, idx, api=None):
                self._api = api
                self._opened = True
                opened_apis.append(api)

            def isOpened(self):
                return self._opened

            def set(self, prop, val):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 320
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 240
                if prop == cv2.CAP_PROP_FPS:
                    return 30
                if prop == cv2.CAP_PROP_FOURCC:
                    return cv2.VideoWriter_fourcc(*"MJPG")
                return 0

            def read(self):
                # MSMF returns empty frames to simulate UVC first-frame hang
                if self._api == cv2.CAP_MSMF:
                    return False, None
                if stall_mode["active"]:
                    return False, None
                return True, good_frame

            def release(self):
                self._opened = False

        with mock.patch("sensor.camera_capture.cv2.VideoCapture", side_effect=_ScriptedCap):
            cam = LatestFrameCamera(0, target_w=320, target_h=240, target_fps=30, is_pscam=False)
            try:
                # Age _open_ts by 2.5s so MSMF->DSHOW fallback fires immediately without waiting 2 real seconds
                cam._open_ts = time.perf_counter() - 2.5
                deadline = time.perf_counter() + 2.0
                while cam._webcam_backend_name != "DSHOW" and time.perf_counter() < deadline:
                    time.sleep(0.01)
                self.assertEqual(cam._webcam_backend_name, "DSHOW")
                self.assertGreaterEqual(cam._stall_recovery_count, 1)

                # Wait until at least one good DSHOW frame arrives
                deadline = time.perf_counter() + 1.5
                while cam.frame_seq < 1 and time.perf_counter() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(cam.frame_seq, 1)

                # Now induce a mid-session USB stall (>20 consecutive failed reads)
                prev_rec = cam._stall_recovery_count
                cam._last_recovery_ts = time.perf_counter() - 5.0
                stall_mode["active"] = True
                deadline = time.perf_counter() + 2.0
                while cam._stall_recovery_count <= prev_rec and time.perf_counter() < deadline:
                    time.sleep(0.01)
                self.assertGreater(cam._stall_recovery_count, prev_rec)
            finally:
                stall_mode["active"] = False
                cam.release()

    def test_ps4_camera_never_forces_mjpg_fourcc(self):
        from sensor.camera_capture import LatestFrameCamera

        set_calls = []

        class _PSCap:
            def __init__(self, idx, api=None):
                self._opened = True

            def isOpened(self):
                return self._opened

            def set(self, prop, val):
                set_calls.append((prop, val))
                return True

            def get(self, prop):
                return 640 if prop == cv2.CAP_PROP_FRAME_WIDTH else (480 if prop == cv2.CAP_PROP_FRAME_HEIGHT else 60)

            def read(self):
                time.sleep(0.02)
                return False, None

            def release(self):
                self._opened = False

        with (
            mock.patch("sensor.camera_capture.cv2.VideoCapture", side_effect=_PSCap),
            mock.patch("sensor.camera_capture.FrameBusReader", return_value=None),
        ):
            cam = LatestFrameCamera(
                0, target_w=1280, target_h=800, target_fps=60, is_pscam=True, ps4_backend_mode="pscam4win"
            )
            try:
                fourcc_sets = [c for c in set_calls if c[0] == cv2.CAP_PROP_FOURCC]
                self.assertEqual(fourcc_sets, [])
            finally:
                cam.release()


class TestPS4DriverInstallerAndUI(unittest.TestCase):
    def test_inf_has_no_missing_catalog_file(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        inf_path = PS4DriverInstaller.get_inf_path()
        self.assertTrue(inf_path.is_file())
        content = inf_path.read_text(encoding="utf-8", errors="ignore")
        self.assertNotIn("CatalogFile", content)
        self.assertIn("VID_05A9&PID_0580", content)
        self.assertIn("VID_05A9&PID_058A", content)
        self.assertIn("WinUSB", content)

    def test_install_or_repair_driver_detailed_status_codes(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        # 1. Already installed
        with mock.patch.object(
            PS4DriverInstaller,
            "verify_driver_status",
            return_value={
                "winusb_interface_active": True,
                "driver_store_staged": True,
                "status_text": "Ready",
            },
        ):
            res = PS4DriverInstaller.install_or_repair_driver_detailed(force_reinstall=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["code"], "already_installed")

        # 2. UAC cancelled
        with (
            mock.patch.object(
                PS4DriverInstaller,
                "verify_driver_status",
                return_value={
                    "winusb_interface_active": False,
                    "driver_store_staged": False,
                    "status_text": "Missing",
                },
            ),
            mock.patch.object(
                PS4DriverInstaller,
                "_run_signed_catalog_install_elevated",
                return_value=(False, "Elevation cancelled by user (UAC declined)."),
            ),
            mock.patch.object(PS4DriverInstaller, "is_driver_installed", return_value=False),
            mock.patch.object(PS4DriverInstaller, "get_fallback_installer_path", return_value=None),
        ):
            res = PS4DriverInstaller.install_or_repair_driver_detailed()
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "cancelled")

        # 3. Group Policy / DSE block falls back to dse_blocked
        with (
            mock.patch.object(
                PS4DriverInstaller,
                "verify_driver_status",
                return_value={
                    "winusb_interface_active": False,
                    "driver_store_staged": False,
                    "status_text": "Missing",
                },
            ),
            mock.patch.object(
                PS4DriverInstaller,
                "_run_signed_catalog_install_elevated",
                return_value=(False, "Signed WinUSB installer failed (code 259)."),
            ),
            mock.patch.object(PS4DriverInstaller, "is_driver_installed", return_value=False),
            mock.patch.object(PS4DriverInstaller, "get_fallback_installer_path", return_value=None),
        ):
            res = PS4DriverInstaller.install_or_repair_driver_detailed()
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "dse_blocked")

    def test_signed_catalog_inf_preparation_and_ps1_script(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        inf_src = PS4DriverInstaller.get_inf_path()
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "pkg"
            pkg_dir.mkdir(parents=True, exist_ok=True)
            dst_inf = pkg_dir / "legacy_pscam_device.inf"
            PS4DriverInstaller._prepare_inf_with_catalog(inf_src, dst_inf)
            staged = dst_inf.read_text(encoding="utf-8")
            self.assertIn("CatalogFile = legacy_pscam_device.cat", staged)
            self.assertIn("VID_05A9&PID_0580", staged)
            # Original repo INF remains clean without missing CatalogFile
            self.assertNotIn("CatalogFile", inf_src.read_text(encoding="utf-8"))

            ps1 = PS4DriverInstaller._build_signed_install_ps1(
                pkg_dir=pkg_dir,
                inf_name="legacy_pscam_device.inf",
                cat_name="legacy_pscam_device.cat",
                progress_file=Path(tmp) / "progress.txt",
                result_file=Path(tmp) / "result.txt",
            )
            self.assertIn("New-SelfSignedCertificate", ps1)
            self.assertIn("New-FileCatalog", ps1)
            self.assertIn("Set-AuthenticodeSignature", ps1)
            self.assertIn("Cert:\\LocalMachine\\Root", ps1)
            self.assertIn("Cert:\\LocalMachine\\TrustedPublisher", ps1)
            self.assertIn("pnputil.exe", ps1)
            self.assertIn("/scan-devices", ps1)

    def test_download_zadig_helper_rejects_corrupt_and_caches_valid(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            # 1. Invalid (non-PE / too small) payload must be rejected
            bad_resp = mock.MagicMock()
            bad_resp.__enter__.return_value = bad_resp
            bad_resp.read.return_value = b"not an exe"
            with (
                mock.patch("sensor.config_manager.get_app_data_dir", return_value=app_dir),
                mock.patch("urllib.request.urlopen", return_value=bad_resp),
            ):
                ok, path_obj, msg = PS4DriverInstaller.download_zadig_helper()
                self.assertFalse(ok)
                self.assertIsNone(path_obj)
                self.assertIn("integrity", msg.lower())

            # 2. Valid PE header + >1 MB payload + matching SHA-256 must succeed and cache atomically
            import hashlib
            good_payload = b"MZ" + (b"\x00" * 1_100_000)
            good_sha = hashlib.sha256(good_payload).hexdigest()
            good_resp = mock.MagicMock()
            good_resp.__enter__.return_value = good_resp
            good_resp.read.return_value = good_payload
            with (
                mock.patch.object(PS4DriverInstaller, "ZADIG_SHA256", good_sha),
                mock.patch("sensor.config_manager.get_app_data_dir", return_value=app_dir),
                mock.patch("urllib.request.urlopen", return_value=good_resp),
            ):
                ok, path_obj, msg = PS4DriverInstaller.download_zadig_helper()
                self.assertTrue(ok)
                self.assertIsNotNone(path_obj)
                self.assertTrue(path_obj.is_file())
                self.assertEqual(path_obj.stat().st_size, len(good_payload))

    def test_qt_ps4_driver_button_visibility_states(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI

        _ = QApplication.instance() or QApplication([])
        gui = LegacySensorGUI(auto_discover=False)
        try:
            gui._apply_pscam_state({"state": "NOT_INSTALLED"})
            self.assertFalse(gui.btn_install_ps4_driver.isHidden())
            self.assertIn("Install", gui.btn_install_ps4_driver.text())

            gui._apply_pscam_state({"state": "DRIVER_STOPPED"})
            self.assertFalse(gui.btn_install_ps4_driver.isHidden())
            self.assertIn("Repair", gui.btn_install_ps4_driver.text())

            gui._apply_pscam_state({"state": "DISCONNECTED"})
            self.assertTrue(gui.btn_install_ps4_driver.isHidden())

            gui._apply_pscam_state({"state": "READY"})
            self.assertTrue(gui.btn_install_ps4_driver.isHidden())

            # Clean progress bar updates step text, percentage, and visibility
            self.assertTrue(gui.ps4_driver_progress_box.isHidden())
            gui._on_ps4_driver_progress(45, "Registering WinUSB INF via pnputil (waiting for UAC)...")
            self.assertFalse(gui.ps4_driver_progress_box.isHidden())
            self.assertEqual(gui.ps4_driver_progress_bar.value(), 45)
            self.assertEqual(gui.lbl_ps4_driver_pct.text(), "45%")
            self.assertIn("pnputil", gui.lbl_ps4_driver_step.text())
            gui._hide_ps4_driver_progress()
            self.assertTrue(gui.ps4_driver_progress_box.isHidden())
        finally:
            gui.close()


if __name__ == "__main__":
    unittest.main()
