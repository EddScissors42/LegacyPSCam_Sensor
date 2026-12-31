"""
Tests for Zero-Copy Hot-Path NumPy Buffers & 30 Hz IPC BGRA Rate-Limiting:
  - PS4CameraBackend demux_stereo_frame_yuy2 / yuy2_to_bgr in-place dst reuse & ping-pong ring
  - AsyncBridgeImageWorker 30 Hz BGRA cap (keeps 60 Hz mask-only updates & tracks bgra_writes / mask_only_writes)
  - compose_player_index_mask in-place out_buf reuse
  - TrackingOverlay silhouette scratch buffer reuse
  - ConfigManager ipc_bgra_fps_cap default & sanitization
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from sensor.ps4_backend.frame_streamer import _PICTURE_RING
from sensor.config_manager import ConfigManager
from sensor.ps4_backend.constants import IspGeometry
from sensor.ps4_backend.frame_streamer import (
    PS4CameraBackend,
    demux_stereo_frame_yuy2,
    yuy2_to_bgr,
)
from skalitz.engine.async_pipeline import AsyncBridgeImageWorker
from skalitz.engine.player_slot import PlayerFrame, compose_player_index_mask
from skalitz.overlay import TrackingOverlay


class _DummyBridge:
    def __init__(self):
        self.calls = []

    def write_image_only(self, frame_bgr, mask, **kwargs):
        self.calls.append((frame_bgr is not None, mask is not None, bool(kwargs.get("skip_bgra", False))))


class TestZeroCopyAndBgraCap(unittest.TestCase):
    def test_ps4_demux_and_yuy2_to_bgr_zero_copy_dst(self):
        geom = IspGeometry(frame_index=1, interval_100ns=166666, row_px=200, rows=40, eye_w=64, eye_h=40, fps=60)
        rng = np.random.default_rng(42)
        raw = rng.integers(0, 256, size=geom.frame_bytes, dtype=np.uint8)

        ref_l, ref_r = demux_stereo_frame_yuy2(raw, geom)
        dst_l = np.empty((geom.eye_h, geom.eye_w, 2), dtype=np.uint8)
        dst_r = np.empty((geom.eye_h, geom.eye_w, 2), dtype=np.uint8)
        out_l, out_r = demux_stereo_frame_yuy2(raw, geom, dst_left=dst_l, dst_right=dst_r)

        self.assertIs(out_l, dst_l)
        self.assertIs(out_r, dst_r)
        np.testing.assert_array_equal(out_l, ref_l)
        np.testing.assert_array_equal(out_r, ref_r)

        ref_bgr = yuy2_to_bgr(ref_r)
        dst_bgr = np.empty((geom.eye_h, geom.eye_w, 3), dtype=np.uint8)
        out_bgr = yuy2_to_bgr(out_r, dst=dst_bgr)
        self.assertIs(out_bgr, dst_bgr)
        np.testing.assert_array_equal(out_bgr, ref_bgr)

    def test_ps4_backend_ping_pong_ring_reuses_buffers_safely(self):
        geom = IspGeometry(frame_index=1, interval_100ns=166666, row_px=140, rows=20, eye_w=32, eye_h=20, fps=60)
        be = PS4CameraBackend(target_w=32, target_h=20, target_fps=60)
        raw1 = np.full(geom.frame_bytes, 40, dtype=np.uint8)
        raw2 = np.full(geom.frame_bytes, 120, dtype=np.uint8)
        raw3 = np.full(geom.frame_bytes, 200, dtype=np.uint8)

        be._publish_raw_frame(raw1, geom, pts=1)
        p1 = be.read_synced_pair(only_new=True)
        self.assertIsNotNone(p1)
        bgr1, mono1 = p1[0], p1[1]

        be._publish_raw_frame(raw2, geom, pts=2)
        p2 = be.read_synced_pair(only_new=True)
        self.assertIsNotNone(p2)
        bgr2, mono2 = p2[0], p2[1]
        # Ping-pong: frame 2 must occupy a distinct buffer so frame 1 is not overwritten in flight
        self.assertIsNot(bgr1, bgr2)
        self.assertIsNot(mono1, mono2)

        # A picture stays untouched while the slower readers (inference, preview) still use it...
        for pts in range(3, _PICTURE_RING + 1):
            be._publish_raw_frame(raw3, geom, pts=pts)
            pn = be.read_synced_pair(only_new=True)
            self.assertIsNot(pn[0], bgr1)
            self.assertIsNot(pn[1], mono1)
        # ...and after a whole turn of the ring its buffer is used again (no new allocation)
        be._publish_raw_frame(raw3, geom, pts=_PICTURE_RING + 1)
        again = be.read_synced_pair(only_new=True)
        self.assertIs(again[0], bgr1)
        self.assertIs(again[1], mono1)

    def test_async_bridge_image_worker_30hz_bgra_cap(self):
        # A wide cap window (5 Hz = 200 ms) and waiting for each write keep this deterministic on slow
        # CI runners; the 30 Hz default uses the same code path.
        bridge = _DummyBridge()
        worker = AsyncBridgeImageWorker(bridge, bgra_fps_cap=5.0)
        worker.start()

        def _wait_writes(n: int, timeout: float = 2.0) -> None:
            deadline = time.perf_counter() + timeout
            while worker.writes_completed < n and time.perf_counter() < deadline:
                time.sleep(0.002)

        try:
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            mask = np.full((240, 320), 1, dtype=np.uint8)

            # 1st frame must write full BGRA
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            _wait_writes(1)
            # 2nd frame inside the cap window must skip BGRA (mask-only update)
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            _wait_writes(2)
            # 3rd frame after the window must write full BGRA again
            time.sleep(0.25)
            worker.submit(frame, mask, tracked=True, tracked_mask=1)
            _wait_writes(3)
        finally:
            worker.stop()

        self.assertEqual(worker.bgra_writes, 2)
        self.assertEqual(worker.mask_only_writes, 1)
        self.assertEqual(worker.writes_completed, worker.bgra_writes + worker.mask_only_writes)
        diag = worker.diagnostics()
        self.assertRegex(diag, r"img_writes=3 img_dropped=0 img_lag=\d+\.\dms img_job=\d+\.\dms")
        self.assertIn("img_writes=0", worker.diagnostics(), "the window resets after each report")

    def test_compose_player_index_mask_reuses_out_buf(self):
        m = np.zeros((240, 320), dtype=np.uint8)
        m[20:100, 40:120] = 255
        pf = PlayerFrame(slot_index=0, tracked=True, body_mask=m, center_z=2.0)
        out_buf = np.empty((240, 320), dtype=np.uint8)

        res = compose_player_index_mask([pf], width=320, height=240, out_buf=out_buf)
        self.assertIs(res, out_buf)
        self.assertEqual(int(res[50, 80]), 1)
        self.assertEqual(int(res[0, 0]), 0)

    def test_overlay_silhouette_reuses_scratch_buffers(self):
        ov = TrackingOverlay(show_hud=False)
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        mask = np.zeros((240, 320), dtype=np.uint8)
        mask[40:180, 90:220] = 255

        ov.draw_player_silhouette(frame, mask)
        t_buf = ov._sil_tinted_buf
        b_buf = ov._sil_blended_buf
        self.assertIsNotNone(t_buf)
        self.assertIsNotNone(b_buf)

        ov.draw_player_silhouette(frame, mask)
        self.assertIs(ov._sil_tinted_buf, t_buf)
        self.assertIs(ov._sil_blended_buf, b_buf)

    def test_config_manager_ipc_bgra_fps_cap_default_and_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(cfg_path))
            self.assertAlmostEqual(float(cm.config["ipc_bgra_fps_cap"]), 30.0, places=1)
            cm.config["ipc_bgra_fps_cap"] = 120.0
            cm.save()
            cm2 = ConfigManager(config_path=str(cfg_path))
            self.assertAlmostEqual(float(cm2.config["ipc_bgra_fps_cap"]), 60.0, places=1)


if __name__ == "__main__":
    unittest.main()
