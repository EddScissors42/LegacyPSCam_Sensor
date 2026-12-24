"""
Unit tests for:
  1. `sensor.cpu_scheduler` (hybrid & symmetric CPU topology, anti-contention core partitioning, thread QoS).
  2. 2-Worker Pipelined MediaPipe Relay (`MediaPipePoseBackend.submit_video_relay`,
     `SkalitzTracker.prepare_relay_job` / `finalize_relay_job`, `AsyncPoseWorker` depth-2 FIFO).
"""
from __future__ import annotations

from concurrent.futures import Future
import math
import sys
import threading
import time
import unittest

import numpy as np

from sensor.cpu_scheduler import CpuScheduler, ProcessResourceMonitor, build_cpu_partition_plan
from skalitz.engine.async_pipeline import AsyncBridgeImageWorker, AsyncPoseWorker
from skalitz.engine.tracker import SkalitzTracker
from skalitz.overlay import TrackingOverlay


class _MockRelayBackend:
    """Thread-safe mock backend recording RGB buffers and timestamps submitted to relay."""

    name = "mock_relay"

    def __init__(self) -> None:
        self.submitted = []
        self.snapshots = []

    def detect_video(self, image_rgb, timestamp_ms):
        return []

    def submit_video_relay(self, image_rgb, timestamp_ms):
        # Record both the buffer object identity and a snapshot of its pixel value
        self.submitted.append((id(image_rgb), int(timestamp_ms), int(image_rgb[0, 0, 0])))
        self.snapshots.append(image_rgb)
        fut: Future = Future()
        fut.set_result(([], 12.5))
        return fut

    def close(self) -> None:
        pass


class _MockCamera:
    def __init__(self, total_frames: int = 4) -> None:
        self._remaining = total_frames
        self.last_read_capture_ts = time.perf_counter()

    def read_synced(self, only_new: bool = True):
        if self._remaining <= 0:
            return False, None, None, 60.0
        val = 10 + (5 - self._remaining) * 20
        self._remaining -= 1
        self.last_read_capture_ts = time.perf_counter()
        frame = np.full((240, 320, 3), val, dtype=np.uint8)
        return True, frame, None, 60.0

    def wait_for_new_frame(self, timeout: float = 0.01) -> bool:
        time.sleep(min(timeout, 0.003))
        return False


class _MockBridge:
    def __init__(self) -> None:
        self.pose_writes = 0
        self.image_writes = 0

    def write_pose_only(self, *args, **kwargs):
        self.pose_writes += 1

    def write_image_only(self, *args, **kwargs):
        self.image_writes += 1


class _MockGesture:
    def update_multi(self, *args, **kwargs):
        return {"active": False}


class _MockLogger:
    def record_telemetry_sample(self, *args, **kwargs):
        pass

    def log_throttled(self, *args, **kwargs):
        pass


class _MockGpuAccel:
    active_backend = "cpu"
    last_preproc_ms = 0.0
    last_infer_ms = 12.0
    preproc_ms_ema = 0.0
    infer_ms_ema = 12.0
    frames_gpu = 0
    frames_cpu = 1
    fallback_count = 0

    class caps:
        neural_backend = "mediapipe_cpu"


class TestCpuSchedulerAndRelay(unittest.TestCase):
    def test_hybrid_12_thread_partition_keeps_primary_p_core_free(self):
        # Intel Raptor Lake-U: 2 P-cores (4 threads: 0..3, eff=1) + 8 E-cores (4..11, eff=0)
        cpu_sets = [(i, 1 if i < 4 else 0) for i in range(12)]
        plan = build_cpu_partition_plan(logical_cores=12, cpu_sets=cpu_sets, process_mask=(1 << 12) - 1)

        self.assertTrue(plan.is_hybrid)
        self.assertEqual(plan.p_cores, [0, 1, 2, 3])
        self.assertEqual(plan.e_cores, [4, 5, 6, 7, 8, 9, 10, 11])
        # Auxiliary threads must be pinned to upper E-cores (8..11), NEVER Core 0 or 1
        self.assertEqual(plan.aux_cores, [8, 9, 10, 11])
        self.assertEqual(plan.aux_affinity_mask & 0b11, 0)
        # Relay A and Relay B must have distinct ideal cores away from Core 0/1
        self.assertIn("relay_a", plan.ideal_cores)
        self.assertIn("relay_b", plan.ideal_cores)
        self.assertNotEqual(plan.ideal_cores["relay_a"], plan.ideal_cores["relay_b"])
        self.assertGreaterEqual(plan.ideal_cores["relay_a"], 2)
        self.assertGreaterEqual(plan.ideal_cores["relay_b"], 2)
        self.assertIn("hybrid(P=4,E=8)", plan.summary())

    def test_symmetric_12_thread_and_4_core_plans(self):
        plan_sym = build_cpu_partition_plan(logical_cores=12, cpu_sets=[], process_mask=(1 << 12) - 1)
        self.assertFalse(plan_sym.is_hybrid)
        self.assertGreater(plan_sym.aux_affinity_mask, 0)
        self.assertEqual(plan_sym.aux_affinity_mask & 0b1111, 0)  # Cores 0..3 free for Just Dance

        plan_small = build_cpu_partition_plan(logical_cores=4, cpu_sets=[], process_mask=0b1111)
        self.assertEqual(plan_small.aux_affinity_mask, 0)
        self.assertEqual(plan_small.ideal_cores, {})

    def test_scheduler_live_thread_configure_and_restore(self):
        sched = CpuScheduler()
        # Must execute cleanly without exceptions on Windows and non-Windows
        sched.configure_current_thread("preview")
        sched.restore_current_thread()

    def test_tracker_relay_ping_pong_buffer_isolation_and_fifo(self):
        mock_backend = _MockRelayBackend()
        tracker = SkalitzTracker(max_players=1, backend=mock_backend, cfg={"_target_fps": 60.0})
        try:
            f0 = np.full((240, 320, 3), 40, dtype=np.uint8)
            f1 = np.full((240, 320, 3), 180, dtype=np.uint8)

            job0 = tracker.prepare_relay_job(f0, capture_ts=time.perf_counter())
            job1 = tracker.prepare_relay_job(f1, capture_ts=time.perf_counter())
            self.assertIsNotNone(job0)
            self.assertIsNotNone(job1)

            # Frame 0 and Frame 1 must use distinct ping-pong RGB buffers so N+1 never overwrites N
            self.assertNotEqual(mock_backend.submitted[0][0], mock_backend.submitted[1][0])
            self.assertNotEqual(int(mock_backend.snapshots[0][0, 0, 0]), int(mock_backend.snapshots[1][0, 0, 0]))
            self.assertGreater(mock_backend.submitted[1][1], mock_backend.submitted[0][1])

            res0 = tracker.finalize_relay_job(job0)
            res1 = tracker.finalize_relay_job(job1)
            self.assertIsNotNone(res0)
            self.assertIsNotNone(res1)

            stats = tracker.get_turbo_stats()
            self.assertEqual(stats["frames_relay_1p"], 2)
            self.assertEqual(stats["relay_1p_pct"], 100.0)
        finally:
            tracker.close()

    def test_async_pose_worker_relay_loop_and_thread_init_callbacks(self):
        mock_backend = _MockRelayBackend()
        tracker = SkalitzTracker(max_players=1, backend=mock_backend, cfg={"_target_fps": 60.0})
        cam = _MockCamera(total_frames=4)
        bridge = _MockBridge()
        roles_seen = []
        roles_lock = threading.Lock()

        def _record_role(role: str) -> None:
            with roles_lock:
                roles_seen.append(role)

        img_worker = AsyncBridgeImageWorker(bridge, thread_init_cb=_record_role)
        pose_worker = AsyncPoseWorker(
            camera=cam,
            tracker=tracker,
            bridge=bridge,
            image_worker=img_worker,
            gesture_detector=_MockGesture(),
            session_logger=_MockLogger(),
            gpu_accel=_MockGpuAccel(),
            max_players=1,
            enable_1p_relay=True,
            thread_init_cb=_record_role,
        )
        img_worker.start()
        pose_worker.start()
        try:
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and pose_worker.total_frames < 4:
                time.sleep(0.01)
            self.assertGreaterEqual(pose_worker.total_frames, 4)
            self.assertIsNone(pose_worker.last_error)
            self.assertGreaterEqual(tracker.frames_relay_1p, 4)
            with roles_lock:
                self.assertIn("pose", roles_seen)
                self.assertIn("ipc_image", roles_seen)
        finally:
            pose_worker.stop(timeout=2.0)
            img_worker.stop(timeout=1.5)
            tracker.close()

    def test_kinect_v2_aspect_projection_prevents_horizontal_squeeze(self):
        import cv2
        from skalitz.vision.body_mask import project_mask_to_kinect_v2_aspect

        # Simulate a centered dancer in a 16:10 PS4 Camera (1280x800):
        # True aspect ratio of dancer: 120px tall x 30px wide in 320x240 -> in 1280x800 that's
        # 400px tall x 120px wide (true H/W = 3.333)
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[60:180, 145:175] = 1  # 120px tall x 30px wide in 320x240

        projected = project_mask_to_kinect_v2_aspect(mask, src_aspect=1280.0 / 800.0)
        # Simulate Legacy20.dll expanding 320x240 -> 512x424
        k2_frame = cv2.resize(projected, (512, 424), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(k2_frame)
        k2_h = int(ys.max() - ys.min() + 1)
        k2_w = int(xs.max() - xs.min() + 1)
        # True H/W in 1280x800 was (120/240 * 800) / (30/320 * 1280) = 400 / 120 = 3.333
        self.assertAlmostEqual(k2_h / float(k2_w), 400.0 / 120.0, delta=0.15)

        # Fixed crop: the window never follows the dancer or widens with the body, so a still body
        # part lands on the same output pixels whether the dancer reaches a side or lies wide on the floor.
        still = np.zeros((240, 320), dtype=np.uint8)
        still[60:180, 150:170] = 1
        base = project_mask_to_kinect_v2_aspect(still.copy(), src_aspect=1280.0 / 800.0).copy()
        to_side = still.copy()
        to_side[100:120, 280:318] = 1  # an arm reaching the right edge
        on_floor = still.copy()
        on_floor[170:200, 10:310] = 1  # a body lying across the whole width
        for variant in (to_side, on_floor):
            proj = project_mask_to_kinect_v2_aspect(variant, src_aspect=1280.0 / 800.0)
            self.assertTrue(np.array_equal(proj[60:180] * (base[60:180] > 0), base[60:180]))
            self.assertTrue(np.array_equal(proj[:, :] >= base[:, :], np.ones_like(base, dtype=bool)))

    def test_process_resource_monitor_returns_valid_cpu_and_ram(self):
        mon = ProcessResourceMonitor(sample_interval_s=0.5)
        cpu1, ram1 = mon.sample(force=True)
        self.assertTrue(math.isfinite(cpu1))
        self.assertTrue(math.isfinite(ram1))
        self.assertGreaterEqual(cpu1, 0.0)
        self.assertLessEqual(cpu1, 100.0)
        if sys.platform == "win32":
            self.assertGreater(ram1, 0.0)
        # Immediate non-forced call within sample_interval_s returns cached tuple
        cpu2, ram2 = mon.sample(force=False)
        self.assertEqual((cpu2, ram2), (cpu1, ram1))

    def test_spatial_debug_overlay_normal_and_pip_render_cpu_ram(self):
        ov = TrackingOverlay()
        ov.debug_overlay = True
        joints_3d = [(0.0, 0.0, 2.3, 0.9) for _ in range(25)]
        joints_3d[8] = (0.18, 0.35, 2.3, 0.95)
        joints_3d[11] = (0.35, 0.15, 2.2, 0.95)
        joints_px = [(320.0, 240.0, 0.9) for _ in range(25)]
        joints_px[6] = (250.0, 220.0, 0.9)
        joints_px[7] = (230.0, 200.0, 0.9)
        joints_px[10] = (390.0, 220.0, 0.9)
        joints_px[11] = (410.0, 200.0, 0.9)

        # Normal tracking canvas (640x480)
        normal_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out_normal = ov.draw_spatial_debug(
            normal_frame,
            kinect_joints=joints_3d,
            body_cache_summary={"learning_pct": 85, "floor_y_norm": 0.88},
            pixel_joints=joints_px,
            cpu_usage_pct=24.5,
            ram_usage_mb=218.0,
            cam_fps=60.0,
            track_fps=58.0,
            pip_mode=False,
        )
        self.assertGreater(int(np.count_nonzero(out_normal)), 0)

        # Realistic PiP UI canvas (854x480 downscaled to 320x180 on screen) + compact 360x202
        for pip_w, pip_h in ((854, 480), (360, 202)):
            pip_frame = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
            pip_px = [(x * (pip_w / 640.0), y * (pip_h / 480.0), c) for (x, y, c) in joints_px]
            out_pip = ov.draw_spatial_debug(
                pip_frame,
                kinect_joints=joints_3d,
                body_cache_summary={"learning_pct": 85},
                pixel_joints=pip_px,
                cpu_usage_pct=67.2,
                ram_usage_mb=225.0,
                cam_fps=60.0,
                track_fps=55.0,
                pip_mode=True,
            )
            # Top CPU/RAM banner and bottom EF/Z bar must both be rendered across the PiP width
            self.assertGreater(int(np.count_nonzero(out_pip[: int(pip_h * 0.30), :])), 0)
            self.assertGreater(int(np.count_nonzero(out_pip[int(pip_h * 0.70) :, :])), 0)


if __name__ == "__main__":
    unittest.main()
