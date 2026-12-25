"""
Regression & contract tests for P1 Audit Fixes & Centralized Engine Version:
  - Single-source-of-truth ENGINE_NAME / ENGINE_VERSION in version.py == sensor == skalitz == credits
  - MediaPipePoseBackend.detect_video() self-contained monotonic timestamp guard
  - StereoDepthEngine 2P same-frame cadence deduplication & generation-guarded derived mask cache
  - GPUAccelerator OpenCL active check & locked telemetry helpers
  - AdaptiveSmoother post-tether clamp respects prior feedforward lead & reacquire velocity sync
  - phone_webapp.html hardening (wsGen, backoff, close codes, pagehide cleanup, safe image URLs)
  - auto_updater.py --onedir _internal payload SHA-256 manifest verification
  - DS4Controller _close_handles_on_exit cleanup flag & locked singleton
  - TrackingOverlay silhouette 1D projection ROI renders identically without np.nonzero 2D allocs
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestP1AuditFixes(unittest.TestCase):
    def test_engine_version_single_source_of_truth(self):
        import sensor
        import skalitz
        import version
        from ui.credits_dialog import collect_runtime_info

        self.assertEqual(sensor.ENGINE_NAME, version.ENGINE_NAME)
        self.assertEqual(sensor.ENGINE_VERSION, version.ENGINE_VERSION)
        self.assertEqual(skalitz.ENGINE_NAME, version.ENGINE_NAME)
        self.assertEqual(skalitz.ENGINE_VERSION, version.ENGINE_VERSION)

        info = collect_runtime_info()
        self.assertEqual(info["engine_name"], version.ENGINE_NAME)
        self.assertEqual(info["engine_version"], f"v{version.ENGINE_VERSION}")

    def test_mediapipe_detect_video_enforces_monotonic_timestamps(self):
        from pose_backends.mediapipe.backend import MediaPipePoseBackend

        seen_ts = []

        class FakeDet:
            def detect_for_video(self, img, ts):
                seen_ts.append(ts)
                return MagicMock(pose_world_landmarks=[], pose_landmarks=[], segmentation_masks=[])

            def close(self):
                pass

        be = MediaPipePoseBackend.__new__(MediaPipePoseBackend)
        be.detector = FakeDet()
        be._main_last_ts = 0
        be._slot_detectors = []
        be._slot_pool = None
        be._relay_detectors = []
        be._relay_pools = []

        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        be.detect_video(rgb, 100)
        be.detect_video(rgb, 100)  # duplicate timestamp
        be.detect_video(rgb, 95)   # backwards timestamp
        self.assertEqual(seen_ts, [100, 101, 102])

        be.close()
        self.assertEqual(be._main_last_ts, 0)

    def test_stereo_engine_2p_same_frame_does_not_double_tick(self):
        from skalitz.vision.stereo_matcher import StereoDepthEngine

        eng = StereoDepthEngine()
        left = np.zeros((200, 320, 3), dtype=np.uint8)
        right = np.zeros((200, 320, 3), dtype=np.uint8)

        # Call twice for P1 and P2 on the exact same frame_token
        eng.compute_confirmed_background_mask_cached(left, right, player_z_m=2.0, cadence=6, async_mode=False, frame_token=100)
        tick_after_p1 = eng._bg_mask_tick
        eng.compute_confirmed_background_mask_cached(left, right, player_z_m=2.6, cadence=6, async_mode=False, frame_token=100)
        tick_after_p2 = eng._bg_mask_tick

        self.assertEqual(tick_after_p1, 1)
        self.assertEqual(tick_after_p2, 1, "Second player on same stereo frame_token must not double-increment tick")

        # Next frame_token increments tick once
        eng.compute_confirmed_background_mask_cached(left, right, player_z_m=2.0, cadence=6, async_mode=False, frame_token=101)
        self.assertEqual(eng._bg_mask_tick, 2)
        eng.close()

    def test_gpu_accelerator_rejects_opencl_aux_when_inactive_and_locks_counters(self):
        from skalitz.engine.gpu_accelerator import GPUAccelerator

        acc = GPUAccelerator()
        acc.configure(False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            acc.prepare_ipc_bgra_opencl(frame)

        acc.record_aux_cache_hit()
        acc.record_aux_cache_miss()
        acc.record_aux_throttled()
        self.assertEqual(acc.aux_cache_hits, 1)
        self.assertEqual(acc.aux_cache_misses, 1)
        self.assertEqual(acc.aux_throttled_events, 1)

    def test_adaptive_smoother_reacquire_syncs_prev_out_vel(self):
        from skalitz.kinematics.pose_filters import AdaptiveSmoother

        sm = AdaptiveSmoother()
        base = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
        base[4] = (-0.20, 1.40, 2.0, 0.95)
        base[8] = (0.20, 1.40, 2.0, 0.95)
        base[10] = (0.35, 1.10, 1.95, 0.95)
        base[11] = (0.40, 1.05, 1.90, 0.95)

        sm.apply(base, dt=1.0 / 60.0)
        # Trigger reacquire blend
        sm._reacquire_blend_rem = 0.12
        sm._reacquire_blend_total = 0.12
        moved = list(base)
        moved[10] = (0.55, 1.25, 1.90, 0.95)
        moved[11] = (0.62, 1.22, 1.85, 0.95)
        out = sm.apply(moved, dt=1.0 / 60.0)
        self.assertEqual(len(out), 25)
        self.assertIsNotNone(sm.prev_out_vel)
        # prev_out_vel must remain finite and well-bounded after reacquire blending
        vx, vy, vz = sm.prev_out_vel[10]
        self.assertTrue(all(np.isfinite([vx, vy, vz])))

    def test_phone_webapp_html_hardening_guards(self):
        html = (ROOT_DIR / "webapp" / "static" / "phone_webapp.html").read_text(encoding="utf-8")
        self.assertIn("function isSafeImageUrl(", html)
        self.assertIn("let wsGen = 0;", html)
        self.assertIn("reconnectDelayMs", html)
        self.assertIn("code === 4409", html)
        self.assertIn("cleanupBeforeUnload", html)
        self.assertIn('addEventListener("pagehide"', html)

    def test_auto_updater_onedir_script_includes_internal_manifest_sha256(self):
        from sensor.auto_updater import StagedUpdate, build_update_script

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            staged_dir = root / "stage" / "payload"
            internal_dir = staged_dir / "_internal"
            internal_dir.mkdir(parents=True)
            exe_p = staged_dir / "LegacyPSCam.exe"
            exe_p.write_bytes(b"MZ_FAKE_EXE")
            (internal_dir / "Legacy20.dll").write_bytes(b"MZ_FAKE_DLL")
            (internal_dir / "pose_landmarker_full.task").write_bytes(b"FAKE_TASK")

            staged = StagedUpdate(
                install_mode="onedir",
                tag_name="v1.0.0",
                staged_path=staged_dir,
                staging_root=root / "stage",
                sha256="a" * 64,
                exe_sha256="b" * 64,
            )
            ps1 = build_update_script(staged, root / "install" / "LegacyPSCam.exe", current_pid=99999, relaunch=False)
            self.assertIn("$ExpectedInternalSha256", ps1)
            self.assertIn("Staged _internal manifest SHA-256 verified OK.", ps1)

    def test_ds4_controller_close_flag_and_singleton_lock(self):
        from sensor.ds4_controller import DS4Controller, _global_ds4_lock

        self.assertIsNotNone(_global_ds4_lock)
        ctrl = DS4Controller()
        self.assertFalse(ctrl._close_handles_on_exit)

    def test_overlay_silhouette_1d_projection_renders_cleanly(self):
        from skalitz.overlay import TrackingOverlay

        ov = TrackingOverlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[60:180, 110:210] = 255
        out = ov.draw_player_silhouette(frame, mask, color=(255, 160, 0), alpha=0.30)
        self.assertGreater(int(out[240, 320].sum()), 0)
        self.assertEqual(int(out[10, 10].sum()), 0)

    def test_background_camera_no_black_flicker_after_precomputed_bgra_and_skip_tick(self):
        import os
        from sensor.kinect_shared_memory import (
            IMAGE_BGRA_SIZE,
            IMAGE_HEADER_SIZE,
            IMAGE_H,
            IMAGE_W,
            KinectImageSharedMemory,
        )

        tag = f"Local\\TestBgFlicker_{os.getpid()}"
        shm = KinectImageSharedMemory(tagname=tag)
        try:
            self.assertTrue(shm.is_connected)
            face_bgra = np.full((IMAGE_H, IMAGE_W, 4), 177, dtype=np.uint8)
            mask1 = np.full((240, 320), 1, dtype=np.uint8)
            mask2 = np.full((240, 320), 2, dtype=np.uint8)

            # Frame 0 (even, background + GPU Aux): frame_bgr=None, precomputed_bgra=face_bgra
            self.assertTrue(
                shm.write_image_and_mask(
                    None,
                    mask1,
                    tracked=True,
                    tracked_mask=1,
                    is_player_index_mask=True,
                    skip_bgra=False,
                    precomputed_bgra=face_bgra,
                )
            )
            self.assertTrue(shm._has_bgra_written, "_has_bgra_written must be True after precomputed_bgra write")

            # Frame 1 (odd, background skip_bgra=True): MUST preserve face BGRA (never write black!) while updating mask
            self.assertTrue(
                shm.write_image_and_mask(
                    None,
                    mask2,
                    tracked=True,
                    tracked_mask=2,
                    is_player_index_mask=True,
                    skip_bgra=True,
                    precomputed_bgra=None,
                )
            )
            shm.mm_v2.seek(IMAGE_HEADER_SIZE)
            bgra_sample = shm.mm_v2.read(16)
            self.assertEqual(bgra_sample, bytes([177] * 16), "Background skip_bgra tick overwrote camera with black!")
            shm.mm_v2.seek(IMAGE_HEADER_SIZE + IMAGE_BGRA_SIZE)
            mask_sample = shm.mm_v2.read(8)
            self.assertEqual(mask_sample, bytes([2] * 8), "Silhouette mask failed to update on skip_bgra tick")

            # Frame 2 (tracked mask-only fallback with skip_bgra=False, frame_bgr=None, precomputed_bgra=None)
            self.assertTrue(
                shm.write_image_and_mask(
                    None,
                    mask1,
                    tracked=True,
                    tracked_mask=1,
                    is_player_index_mask=True,
                    skip_bgra=False,
                    precomputed_bgra=None,
                )
            )
            shm.mm_v2.seek(IMAGE_HEADER_SIZE)
            self.assertEqual(shm.mm_v2.read(16), bytes([177] * 16))
        finally:
            shm.close()

    def test_durango_body25_extraction_and_config_manager_lock(self):
        from sensor.config_manager import ConfigManager
        from skalitz.engine import player_slot
        from skalitz.kinematics import durango_body25

        self.assertIs(player_slot.build_durango_body25, durango_body25.build_durango_body25)
        self.assertIs(player_slot._DURANGO_BONE_PARENTS, durango_body25._DURANGO_BONE_PARENTS)

        with tempfile.TemporaryDirectory() as tmpdir:
            cm = ConfigManager(config_path=Path(tmpdir) / "cfg.json")
            cm.set("dark_mode", True)
            self.assertTrue(cm.get("dark_mode"))


if __name__ == "__main__":
    unittest.main()
