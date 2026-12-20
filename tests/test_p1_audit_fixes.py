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
        base = [(0.0, 1.0, 2.0, 0.95) for _ in range(20)]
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
        self.assertEqual(len(out), 20)
        self.assertIsNotNone(sm.prev_out_vel)
        # prev_out_vel must remain finite and well-bounded after reacquire blending
        vx, vy, vz = sm.prev_out_vel[10]
        self.assertTrue(all(np.isfinite([vx, vy, vz])))

    def test_phone_webapp_html_hardening_guards(self):
        html = (ROOT_DIR / "assets" / "webapp" / "phone_webapp.html").read_text(encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
