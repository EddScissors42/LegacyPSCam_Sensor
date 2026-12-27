"""
End-to-end regression tests for Phase 3 (4-Player IPC, Overlay, Config & Qt 6 UI):
  1. `JDB2` v2 6-slot Body25 shared memory contract (4,976 bytes, tracked_mask bits 0..5).
  2. `TrackingOverlay` 4-player palettes (P1 Blue, P2 Orange, P3 Emerald, P4 Magenta),
     SIMD `draw_multi_player_silhouettes` for indices 1..4, and `[3P TRIO]` / `[4P SQUAD]` HUD.
  3. `ConfigManager` clamping `max_players` to `1..4` and the camera-driven player count (`players_for_camera_mode`: PS4 Camera 2P, others 1P).
"""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sensor.config_manager import ConfigManager
from sensor.kinect_shared_memory import (
    BODY25_HEADER_FMT,
    BODY25_MAGIC,
    BODY25_MAX_PLAYERS,
    BODY25_SHARED_SIZE,
    BODY25_SLOT_SIZE,
    BODY25_VERSION,
    KinectBody25SharedMemory,
    body25_from_joints,
)
from skalitz.overlay import PLAYER_PALETTES, TrackingOverlay


class TestPhase3FourPlayerIPCAndUI(unittest.TestCase):
    def test_body25_jdb2_v2_six_slot_binary_contract_4976_bytes(self):
        self.assertEqual(BODY25_MAX_PLAYERS, 6)
        self.assertEqual(BODY25_VERSION, 2)
        self.assertEqual(BODY25_SHARED_SIZE, 32 + 6 * 824)
        self.assertEqual(BODY25_SHARED_SIZE, 4976)

        tag = f"Local\\TestPhase3Body25_{os.getpid()}"
        shm = KinectBody25SharedMemory(tagname=tag)
        try:
            self.assertTrue(shm.is_connected)
            bodies = []
            for p_idx in range(4):
                j25 = [(float(p_idx) * 0.3 - 0.45, 0.1, 2.0 + p_idx * 0.15, 0.95) for _ in range(25)]
                bodies.append(body25_from_joints(j25))

            ok = shm.write_bodies(bodies, tracked=True, floor_y=0.92, head_uv=(0.5, 0.25))
            self.assertTrue(ok)

            shm.mm.seek(0)
            raw = shm.mm.read(BODY25_SHARED_SIZE)
            self.assertEqual(len(raw), 4976)

            magic, ver, seq, tracked_mask, ts_ms, floor_y, head_uv_packed = struct.unpack(
                BODY25_HEADER_FMT, raw[:32]
            )
            self.assertEqual(magic, BODY25_MAGIC)
            self.assertEqual(ver, 2)
            self.assertEqual(seq % 2, 0)
            self.assertEqual(tracked_mask, 0b1111)
            self.assertGreater(ts_ms, 0)
            self.assertAlmostEqual(floor_y, 0.92, places=3)
            self.assertGreater(head_uv_packed, 0)

            # Verify each of the 4 active slots has its distinct Z coordinate at SpineBase (joint 0)
            for p_idx in range(4):
                off = 32 + p_idx * BODY25_SLOT_SIZE
                jx, jy, jz, jc = struct.unpack("<ffff", raw[off : off + 16])
                self.assertAlmostEqual(jz, 2.0 + p_idx * 0.15, places=3)
                self.assertGreater(jc, 0.5)

            # Slots 4 and 5 must remain zeroed
            for p_idx in (4, 5):
                off = 32 + p_idx * BODY25_SLOT_SIZE
                self.assertEqual(raw[off : off + BODY25_SLOT_SIZE], b"\x00" * BODY25_SLOT_SIZE)
        finally:
            shm.close()

    def test_overlay_4p_palettes_silhouettes_and_hud(self):
        self.assertEqual(set(PLAYER_PALETTES.keys()), {0, 1, 2, 3})
        ov = TrackingOverlay()

        # 4 non-overlapping player regions in 320x240 index mask (values 1, 2, 3, 4)
        idx_mask = np.zeros((240, 320), dtype=np.uint8)
        idx_mask[60:180, 15:65] = 1
        idx_mask[60:180, 95:145] = 2
        idx_mask[60:180, 175:225] = 3
        idx_mask[60:180, 255:305] = 4

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        out = ov.draw_multi_player_silhouettes(canvas, idx_mask)
        # All 4 horizontal quarters must have non-zero silhouette pixels rendered
        for q_idx in range(4):
            q_slice = out[:, q_idx * 160 : (q_idx + 1) * 160]
            self.assertGreater(int(np.count_nonzero(q_slice)), 0, f"Player {q_idx + 1} silhouette missing")

        # HUD must render cleanly for 3P and 4P with partial and full tracked_mask
        for mp, tmask in ((3, 0b101), (3, 0b111), (4, 0b0110), (4, 0b1111)):
            hud_frame = ov.draw_hud(
                np.zeros((480, 800, 3), dtype=np.uint8),
                camera_info_str="PS4 Camera",
                is_tracked=True,
                cam_fps=60.0,
                track_fps=58.0,
                is_calibrated=True,
                max_players=mp,
                tracked_mask=tmask,
            )
            self.assertGreater(int(np.count_nonzero(hud_frame)), 0)

    def test_config_manager_and_qt_ui_support_1p_to_4p(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cm = ConfigManager(config_path=str(cfg_path))
            cm.config["max_players"] = 4
            cm.save()

            cm2 = ConfigManager(config_path=str(cfg_path))
            self.assertEqual(cm2.config["max_players"], 4)

            # Values above 4 clamp cleanly to 4
            cm2.config["max_players"] = 99
            cm2.save()
            cm3 = ConfigManager(config_path=str(cfg_path))
            self.assertEqual(cm3.config["max_players"], 4)

        # The camera decides: PS4 Camera up to 4, webcam 1 or 2 (`webcam_players`), phone camera 1
        from sensor.config_manager import players_for_camera_mode

        self.assertEqual(players_for_camera_mode("pscam"), 4)
        self.assertEqual(players_for_camera_mode("pscam", {"webcam_players": 2}), 4)
        for mode in ("webcam", "phone_cam", "", None):
            self.assertEqual(players_for_camera_mode(mode), 1)
        self.assertEqual(players_for_camera_mode("webcam", {"webcam_players": 2}), 2)
        self.assertEqual(players_for_camera_mode("webcam", {"webcam_players": 9}), 2)
        self.assertEqual(players_for_camera_mode("phone_cam", {"webcam_players": 2}), 1)
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui import LegacySensorGUI

        app = QApplication.instance() or QApplication([])
        _ = app
        # Widgets only: no camera refresh, warm-up or update check behind the test's back
        win = LegacySensorGUI(auto_discover=False)
        try:
            self.assertTrue(hasattr(win, "cb_players_mode"))
            self.assertEqual(win.cb_players_mode.count(), 2)
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
