"""
Unit tests for the Phone Controller (iPhone / Android Wi-Fi Motion -> PlayStation Move ZCM2) subsystem.
"""
from __future__ import annotations

import os
import ssl
import sys
import unittest
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class TestPhoneController(unittest.TestCase):
    def test_phone_imu_to_psmove_counts_upright_and_sensitivity(self):
        from sensor.phone_controller import phone_imu_to_psmove_counts
        from sensor.psmove_shared_memory import PSMOVE_ACCEL_COUNTS_PER_G, PSMOVE_GYRO_COUNTS_PER_RAD_S

        acc, gyro = phone_imu_to_psmove_counts((0.0, 1.0, 0.0), (1.0, -0.5, 0.25), sensitivity=1.0)
        self.assertEqual(acc, (0, int(round(PSMOVE_ACCEL_COUNTS_PER_G)), 0))
        self.assertEqual(
            gyro,
            (
                int(round(1.0 * PSMOVE_GYRO_COUNTS_PER_RAD_S)),
                int(round(-0.5 * PSMOVE_GYRO_COUNTS_PER_RAD_S)),
                int(round(0.25 * PSMOVE_GYRO_COUNTS_PER_RAD_S)),
            ),
        )

        # High sensitivity scales gyro & dynamic accel and clamps cleanly to int16
        acc_hi, gyro_hi = phone_imu_to_psmove_counts((0.0, 20.0, 0.0), (50.0, -50.0, 0.0), sensitivity=1.25)
        self.assertEqual(acc_hi[1], 32767)
        self.assertEqual(gyro_hi[0], 32767)
        self.assertEqual(gyro_hi[1], -32767)

    def test_pure_psmove_navigation_flicks_buttons_and_beat_detector(self):
        import math
        from unittest.mock import patch
        from sensor.phone_controller import (
            PhoneControllerServer,
            _SongBeatDetector,
            compute_synthetic_flick_frame,
            normalize_player_rgb,
        )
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
            PSMoveSharedMemory,
        )

        # 1. Verify physically consistent 3D synthetic Hold-T + Flick axes
        acc_up, gyro_up = compute_synthetic_flick_frame("up", 0.5)
        acc_dn, gyro_dn = compute_synthetic_flick_frame("down", 0.5)
        acc_lt, gyro_lt = compute_synthetic_flick_frame("left", 0.5)
        acc_rt, gyro_rt = compute_synthetic_flick_frame("right", 0.5)
        self.assertGreater(gyro_up[0], 4.0)
        self.assertLess(acc_up[2], -0.1)
        self.assertLess(gyro_dn[0], -4.0)
        self.assertGreater(acc_dn[2], 0.1)
        self.assertGreater(gyro_lt[2], 4.0)
        self.assertGreater(acc_lt[0], 0.1)
        self.assertLess(gyro_rt[2], -4.0)
        self.assertLess(acc_rt[0], -0.1)
        for acc in (acc_up, acc_dn, acc_lt, acc_rt):
            self.assertAlmostEqual(math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2), 1.0, places=5)

        # 2. Verify BPM LED Song Beat Detector (menu static -> BPM flash auto-lock -> pause fast unlock)
        self.assertEqual(normalize_player_rgb((63, 45, 0)), (255, 182, 0))
        det = _SongBeatDetector()
        in_song, beat, rgb = det.update((63, 45, 0), 0.0)
        self.assertFalse(in_song)
        self.assertFalse(beat)
        self.assertEqual(rgb, (255, 182, 0))
        # Static menu stays unlocked
        for t in (1.0, 2.0, 3.0):
            in_song, beat, _ = det.update((63, 45, 0), t)
            self.assertFalse(in_song)
            self.assertFalse(beat)
        # First beat flash (100% -> 10%): beat_hit=True, waits for 2nd beat to prevent false positives
        in_song, beat, _ = det.update((255, 180, 0), 4.94)
        self.assertTrue(beat)
        self.assertFalse(in_song)
        det.update((25, 18, 0), 5.07)
        # Second beat flash (~125 BPM, +480 ms) -> Auto Dance Lock engages
        in_song, beat, rgb = det.update((255, 180, 0), 5.42)
        self.assertTrue(beat)
        self.assertTrue(in_song)
        self.assertEqual(rgb, (255, 180, 0))
        det.update((25, 18, 0), 5.55)
        # Pause song: LED jumps to static menu 25% brightness -> fast unlock at >= 0.65s
        in_song, _, _ = det.update((63, 45, 0), 5.70)
        self.assertTrue(in_song)
        in_song, _, _ = det.update((63, 45, 0), 6.40)
        self.assertFalse(in_song)

        # 3. Verify real PSMoveSharedMemory.read_feedback() led_rgb tuple triggers Auto Dance Lock
        import time
        srv = PhoneControllerServer(port=0)
        srv.set_dark_mode(True)
        self.assertTrue(srv.dark_mode)

        shm = PSMoveSharedMemory(name=f"Local\\LegacyPSMoveState_NavTest_{os.getpid()}")
        try:
            srv.running = True
            srv.is_client_connected = True
            sent_cmds = []
            with patch.object(srv, "send_command", side_effect=lambda payload, **_kw: sent_cmds.append(payload) or True):
                srv.start_psmove_streaming(shm=shm)
                shm.write_feedback_for_test(True, (63, 45, 0), fb_seq=2, output_reports=1)
                time.sleep(0.06)
                self.assertEqual(srv._last_feedback_rgb, (255, 182, 0))
                self.assertFalse(srv.in_song)
                # Simulate 2 consecutive BPM beat flashes (100% -> 10% -> 100%)
                shm.write_feedback_for_test(True, (255, 180, 0), fb_seq=4, output_reports=2)
                time.sleep(0.08)
                shm.write_feedback_for_test(True, (25, 18, 0), fb_seq=6, output_reports=3)
                time.sleep(0.22)
                shm.write_feedback_for_test(True, (255, 180, 0), fb_seq=8, output_reports=4)
                # Wait for the feedback poll to pick up the second flash (no fixed sleep: it only has to happen)
                lock_deadline = time.monotonic() + 1.0
                while not srv.in_song and time.monotonic() < lock_deadline:
                    time.sleep(0.01)
                self.assertTrue(srv.in_song, "BPM LED flashes via read_feedback()['led_rgb'] must trigger Auto Dance Lock")
                self.assertTrue(
                    any(c.get("cmd") == "song_state" and c.get("in_song") is True for c in sent_cmds),
                    f"Expected song_state=True command, got: {sent_cmds}",
                )
                srv.stop_psmove_streaming()

            # 4. Verify PhoneControllerServer executes pure PS Move actions with ZERO Win32 keyboard calls
            srv._psmove_shm = shm
            srv._psmove_streaming = True

            recorded_writes = []
            orig_write = shm.write_state

            def _spy_write(*args, **kwargs):
                recorded_writes.append(kwargs)
                return orig_write(*args, **kwargs)

            with patch.object(shm, "write_state", side_effect=_spy_write), patch(
                "sensor.gesture_win32.dispatch_keystroke",
                side_effect=AssertionError("Keyboard dispatch must NOT be used by Phone Controller"),
            ):
                srv._execute_psmove_action("up")
                self.assertTrue(
                    any(
                        (w.get("buttons_mask", 0) & PSMOVE_BTN_TRIGGER)
                        and w.get("trigger_analog") == 255
                        and w.get("gyro_counts", (0, 0, 0))[0] > 3000
                        for w in recorded_writes
                    )
                )

                expected_bits = {
                    "select": PSMOVE_BTN_CROSS | PSMOVE_BTN_MOVE,
                    "back": PSMOVE_BTN_CIRCLE,
                    "filters": PSMOVE_BTN_TRIANGLE,
                    "friends": PSMOVE_BTN_SQUARE,
                    "start": PSMOVE_BTN_START,
                    "ps_select": PSMOVE_BTN_SELECT,
                    "ps": PSMOVE_BTN_PS,
                }
                for act, bit in expected_bits.items():
                    recorded_writes.clear()
                    srv._execute_psmove_action(act)
                    self.assertTrue(
                        any((w.get("buttons_mask", 0) & bit) == bit for w in recorded_writes),
                        f"Expected native PS Move bit {hex(bit)} for action '{act}'",
                    )

                # Unknown / non-whitelisted actions must be rejected cleanly
                self.assertFalse(srv._enqueue_psmove_action("escape"))
                self.assertFalse(srv._enqueue_psmove_action("__evil__"))
        finally:
            srv.running = False
            srv._psmove_streaming = False
            srv._macro_event.set()
            if srv._feedback_thread is not None and srv._feedback_thread.is_alive():
                srv._feedback_thread.join(timeout=1.0)
            if srv._macro_thread is not None and srv._macro_thread.is_alive():
                srv._macro_thread.join(timeout=1.0)
            shm.close()

        # 5. Redesigned WebApp assertions + visual parity between Phone Camera and Phone Controller
        html_path = BASE_DIR / "assets" / "webapp" / "phone_controller.html"
        html = html_path.read_text(encoding="utf-8")
        cam_html = (BASE_DIR / "assets" / "webapp" / "mobile_webapp.html").read_text(encoding="utf-8")
        for needle in (
            'id="touchPad"',
            'id="readyPill"',
            'id="playerBadge"',
            'id="padHint"',
            "Swipe to navigate, click to select",
            "lpscam_pctrl_cid",
            "gesturestart",
            't: "nav"',
            'k: "select"',
            'data-nav="ps_select"',
            'data-nav="ps"',
            'data-nav="start"',
            'data-nav="filters"',
            'data-nav="friends"',
            'data-nav="back"',
            "setSongLocked",
            "detectEdgeDirection",
            "startEdgeRepeat",
            "startNoSleepVideoFallback",
            "levelchange",
            "chargingchange",
            "setPointerCapture",
            "applyTheme",
        ):
            self.assertIn(needle, html)
        for shared_token in ("body.dark", "--ps-blue", "applyTheme", "Legacy PSCam"):
            self.assertIn(shared_token, cam_html)
            self.assertIn(shared_token, html)
        # System bar (Select / PS / Start) sits above touchpad; Back (Circle) sits on far right below
        self.assertLess(html.index('data-nav="ps_select"'), html.index('data-nav="ps"'))
        self.assertLess(html.index('data-nav="ps"'), html.index('data-nav="start"'))
        self.assertLess(html.index('data-nav="start"'), html.index('id="touchPad"'))
        self.assertGreater(html.index('data-nav="back"'), html.index('data-nav="friends"'))
        self.assertNotIn(">Filters<", html)
        self.assertNotIn(">Friends<", html)
        for forbidden in (
            "pointerleave",
            "HOLD T",
            "Pair Move",
            "hero-sphere",
            "lock-orb",
            "enter-badge",
            "btnDanceLock",
            'id="permCard"',
            'id="btnEnable"',
        ):
            self.assertNotIn(forbidden, html)

    def test_phone_controller_server_https_webapp_and_psmove_shm_roundtrip(self):
        from sensor.phone_controller import PhoneControllerServer
        from sensor.psmove_shared_memory import (
            PSMOVE_BTN_CIRCLE,
            PSMOVE_BTN_CROSS,
            PSMOVE_BTN_MOVE,
            PSMOVE_BTN_TRIGGER,
            PSMoveSharedMemory,
        )

        srv = PhoneControllerServer(port=0)
        shm = PSMoveSharedMemory(name=f"Local\\LegacyPSMoveState_PhoneCtrlTest_{os.getpid()}")
        try:
            self.assertTrue(srv.start(bind_host="127.0.0.1"))
            self.assertGreater(srv.actual_port, 0)
            qr = srv.generate_qr_matrix()
            self.assertGreaterEqual(len(qr), 21)

            # Verify HTTPS WebApp serves phone_controller.html for valid token and expired page for bad token
            ctx = ssl._create_unverified_context()
            valid_url = f"https://127.0.0.1:{srv.actual_port}/?t={srv.session_token}"
            with urllib.request.urlopen(valid_url, context=ctx, timeout=4.0) as resp:
                html = resp.read().decode("utf-8")
            self.assertIn("Phone Controller", html)
            self.assertIn("Touch Navigation Trackpad", html)
            self.assertIn("requestPermission", html)
            self.assertNotIn("__NOSLEEP_MP4_B64__", html)
            self.assertIn("data:video/mp4;base64,", html)

            # Verify embedded H.264 Baseline silent keep-awake MP4 decodes cleanly
            from sensor.phone_controller import build_silent_nosleep_mp4
            mp4_bytes = build_silent_nosleep_mp4()
            self.assertIn(b"ftyp", mp4_bytes[:16])
            self.assertIn(b"avc1", mp4_bytes)
            self.assertGreater(len(mp4_bytes), 1500)

            bad_url = f"https://127.0.0.1:{srv.actual_port}/?t=invalid_tok"
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(bad_url, context=ctx, timeout=4.0)
            self.assertEqual(ctx_err.exception.code, 403)
            exp_html = ctx_err.exception.read().decode("utf-8")
            ctx_err.exception.close()
            self.assertIn("Expired", exp_html)

            # Start streaming to isolated PSMoveSharedMemory and inject hello + battery + imu messages
            srv.start_psmove_streaming(shm=shm)
            # iOS Safari sends battery=None (Battery API blocked by WebKit): must NOT fake 100%
            srv._process_client_message({"t": "hello", "device": "iPhone / iPad", "platform": "ios", "battery": None})
            self.assertIsNone(srv.get_status()["battery"])
            # Android live battery update event
            srv._process_client_message({"t": "battery", "battery": 64, "charging": True})
            self.assertEqual(srv.get_status()["battery"], 64)
            self.assertTrue(srv.get_status()["is_charging"])
            srv._process_client_message({"t": "hello", "device": "iPhone 15", "platform": "ios", "battery": 85})
            srv._process_client_message({
                "t": "imu",
                "ax": 0.0,
                "ay": 1.0,
                "az": 0.0,
                "gx": 0.5,
                "gy": -0.2,
                "gz": 0.1,
                "b": {"cross": True, "circle": True, "r2": True},
            })

            st = srv.get_status()
            self.assertTrue(st["sensors_active"])
            self.assertEqual(st["device_name"], "iPhone 15")
            self.assertEqual(st["platform"], "ios")

            shm_state = shm.read_sensor_state()
            self.assertTrue(shm_state["active"])
            expected_mask = PSMOVE_BTN_CROSS | PSMOVE_BTN_MOVE | PSMOVE_BTN_CIRCLE | PSMOVE_BTN_TRIGGER
            self.assertEqual(shm_state["buttons_mask"] & expected_mask, expected_mask)
            self.assertEqual(shm_state["trigger_analog"], 255)
            self.assertGreater(shm_state["accel_counts"][1], 3500)
        finally:
            srv.stop()
            shm.close()

    def test_emulator_and_config_support_phone_ctrl(self):
        from sensor.config_manager import ConfigManager
        from sensor.kinect_emulator import KinectEmulatorDaemon

        clean = ConfigManager._sanitize_loaded_config({
            "camera_mode": "phone_ctrl",
            "phone_ctrl_port": 8444,
            "phone_ctrl_sensitivity": 1.25,
        })
        self.assertEqual(clean["camera_mode"], "phone_ctrl")
        self.assertEqual(clean["phone_ctrl_port"], 8444)
        self.assertAlmostEqual(clean["phone_ctrl_sensitivity"], 1.25)

        emu = KinectEmulatorDaemon(cfg={"camera_mode": "phone_ctrl"})
        self.assertTrue(emu._is_ds4_mode(), "phone_ctrl must activate LegacyMove PS Move ZCM2 injection")

    def test_four_player_slots_isolation_and_reconnect_reservation(self):
        from sensor.phone_controller import PhoneControllerServer
        from sensor.psmove_shared_memory import (
            PSMOVE_BTN_CIRCLE,
            PSMOVE_BTN_SQUARE,
            PSMOVE_MAX_SLOTS,
            PSMoveSharedMemory,
            get_psmove_slot_name,
        )

        self.assertEqual(PSMOVE_MAX_SLOTS, 4)
        self.assertEqual(get_psmove_slot_name(0), "Local\\LegacyPSMoveState")
        self.assertEqual(get_psmove_slot_name(1), "Local\\LegacyPSMoveState_1")
        self.assertEqual(get_psmove_slot_name(2), "Local\\LegacyPSMoveState_2")
        self.assertEqual(get_psmove_slot_name(3), "Local\\LegacyPSMoveState_3")

        srv = PhoneControllerServer(port=0)
        shms = {
            i: PSMoveSharedMemory(name=f"Local\\LegacyPSMoveState_4PTest_{os.getpid()}_{i}")
            for i in range(4)
        }
        try:
            srv.start_psmove_streaming(shm_map=shms)
            # Sequential connects fill P1 -> P2 -> P3 -> P4 automatically
            fake_socks = [object() for _ in range(5)]
            s0, _ = srv._allocate_or_reclaim_slot(fake_socks[0], "192.168.1.10", "cid_p1")
            s1, _ = srv._allocate_or_reclaim_slot(fake_socks[1], "192.168.1.11", "cid_p2")
            s2, _ = srv._allocate_or_reclaim_slot(fake_socks[2], "192.168.1.12", "cid_p3")
            s3, _ = srv._allocate_or_reclaim_slot(fake_socks[3], "192.168.1.13", "cid_p4")
            self.assertEqual([s0.slot_idx, s1.slot_idx, s2.slot_idx, s3.slot_idx], [0, 1, 2, 3])
            self.assertEqual(srv.connected_count, 4)

            # 5th phone rejected when all 4 slots are full
            s4, _ = srv._allocate_or_reclaim_slot(fake_socks[4], "192.168.1.14", "cid_p5")
            self.assertIsNone(s4)

            # Independent per-slot inputs: P2's buttons never bleed into P1
            srv._process_client_message(
                {"t": "imu", "ax": 0.0, "ay": 1.0, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": 0.0, "b": {"circle": True}},
                slot_idx=0,
            )
            srv._process_client_message(
                {"t": "imu", "ax": 0.0, "ay": 1.0, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": 0.0, "b": {"square": True}},
                slot_idx=1,
            )
            st_p1 = shms[0].read_sensor_state()
            st_p2 = shms[1].read_sensor_state()
            self.assertEqual(st_p1["buttons_mask"] & PSMOVE_BTN_CIRCLE, PSMOVE_BTN_CIRCLE)
            self.assertEqual(st_p1["buttons_mask"] & PSMOVE_BTN_SQUARE, 0)
            self.assertEqual(st_p2["buttons_mask"] & PSMOVE_BTN_SQUARE, PSMOVE_BTN_SQUARE)
            self.assertEqual(st_p2["buttons_mask"] & PSMOVE_BTN_CIRCLE, 0)

            # Temporary disconnect (screen lock) on P2 keeps Slot 1 exclusively reserved
            with srv._lock:
                srv.slots[1].client_sock = None
                srv.slots[1].is_client_connected = False
            slots_st = srv.get_slots_status()
            self.assertTrue(slots_st[1]["reserved"])
            self.assertTrue(slots_st[1]["reconnecting"])

            # A different phone CANNOT steal P2's reserved slot (all 4 slots still reserved)
            s_other, _ = srv._allocate_or_reclaim_slot(object(), "192.168.1.99", "cid_intruder")
            self.assertIsNone(s_other)

            # Original P2 phone wakes up and reclaims its exact Slot 1
            s1_back, _ = srv._allocate_or_reclaim_slot(object(), "192.168.1.11", "cid_p2")
            self.assertIsNotNone(s1_back)
            self.assertEqual(s1_back.slot_idx, 1)

            # Explicit host Remove (`×`) frees Slot 1 so a brand-new phone fills Slot 1 next
            self.assertTrue(srv.remove_slot(1))
            self.assertFalse(srv.slots[1].reserved)
            s_new, _ = srv._allocate_or_reclaim_slot(object(), "192.168.1.99", "cid_new_p2")
            self.assertIsNotNone(s_new)
            self.assertEqual(s_new.slot_idx, 1)
        finally:
            srv.stop()
            for shm in shms.values():
                shm.close()

    def test_qt_gui_fifth_sidebar_tab_phone_controller(self):
        import json
        import tempfile
        from pathlib import Path
        from sensor.config_manager import DEFAULT_CONFIG
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.gui_qt import LegacySensorQtGUI

        prev_appdata = os.environ.get("APPDATA")
        with tempfile.TemporaryDirectory(prefix="legacy_pctrl_qt_", ignore_cleanup_errors=True) as tmp_appdata:
            os.environ["APPDATA"] = tmp_appdata
            app_dir = Path(tmp_appdata) / "LegacyPSCam_Sensor"
            app_dir.mkdir(parents=True, exist_ok=True)
            seed_cfg = dict(DEFAULT_CONFIG)
            seed_cfg["phone_cam_port"] = 0
            seed_cfg["phone_ctrl_port"] = 0
            (app_dir / "config.json").write_text(json.dumps(seed_cfg), encoding="utf-8")

            app = QApplication.instance() or QApplication([])
            win = LegacySensorQtGUI(auto_discover=False)
            try:
                self.assertTrue(hasattr(win, "card_phone_ctrl"))
                self.assertTrue(hasattr(win, "page_phone_ctrl"))
                self.assertTrue(hasattr(win, "lbl_pctrl_qr"))
                self.assertTrue(hasattr(win, "cb_pctrl_sens"))
                self.assertTrue(hasattr(win, "pctrl_qr_dialog"))
                self.assertEqual(len(win.pctrl_slot_cards), 4)
                self.assertEqual(len(win.pctrl_slot_add_btns), 4)
                self.assertEqual(len(win.pctrl_slot_remove_btns), 4)
                self.assertFalse(hasattr(win, "lbl_pctrl_accel"))
                self.assertFalse(hasattr(win, "pctrl_bridge_box"))
                self.assertFalse(hasattr(win, "chk_pctrl_sync_fb"))

                win._set_mode("phone_ctrl", animate=False, persist=False)
                self.assertEqual(win.cfg["camera_mode"], "phone_ctrl")
                self.assertEqual(win.btn_start.text(), "START PHONE CONTROLLER")
                self.assertEqual(win.stacked_view.currentIndex(), 3)

                # 0 players connected -> first-connection inline QR card shown (matching Phone Camera),
                # 4-slot connected card hidden until first phone pairs
                win._update_phone_ctrl_status()
                self.assertTrue(hasattr(win, "phone_ctrl_disconnected_box"))
                self.assertTrue(hasattr(win, "lbl_pctrl_inline_qr"))
                self.assertFalse(win.phone_ctrl_disconnected_box.isHidden())
                self.assertTrue(win.phone_ctrl_connected_card.isHidden())
                self.assertFalse(win.pctrl_slot_add_btns[0].isHidden())
                self.assertTrue(win.pctrl_slot_filled_boxes[0].isHidden())
                self.assertTrue(win.pctrl_qr_dialog.isHidden())

                # Simulate Player 1 connecting -> switches to 4-slot UI with "+ Add Player" for P2..P4
                orig_get_status = win.controller.devices.get_phone_ctrl_status
                try:
                    win.controller.devices.get_phone_ctrl_status = lambda: {
                        "connected_count": 1,
                        "max_slots": 4,
                        "slots": [
                            {
                                "slot_idx": 0,
                                "reserved": True,
                                "connected": True,
                                "reconnecting": False,
                                "sensors_active": True,
                                "in_song": False,
                                "rgb": (0, 112, 209),
                                "device_name": "iPhone",
                                "battery": 88,
                                "is_charging": False,
                            },
                            {"slot_idx": 1, "reserved": False, "connected": False},
                            {"slot_idx": 2, "reserved": False, "connected": False},
                            {"slot_idx": 3, "reserved": False, "connected": False},
                        ],
                    }
                    win._update_phone_ctrl_status()
                    self.assertTrue(win.phone_ctrl_disconnected_box.isHidden())
                    self.assertFalse(win.phone_ctrl_connected_card.isHidden())
                    self.assertTrue(win.pctrl_slot_add_btns[0].isHidden())
                    self.assertFalse(win.pctrl_slot_filled_boxes[0].isHidden())
                    self.assertFalse(win.pctrl_slot_add_btns[1].isHidden())
                finally:
                    win.controller.devices.get_phone_ctrl_status = orig_get_status

                # Clicking "+ Add Player" opens the centered QR modal dialog in front of settings
                win._open_phone_ctrl_qr_dialog()
                self.assertFalse(win.pctrl_qr_dialog.isHidden())
                win.pctrl_qr_dialog.close()
            finally:
                win.controller.cleanup()
                win.close()
                app.processEvents()
                if prev_appdata is None:
                    os.environ.pop("APPDATA", None)
                else:
                    os.environ["APPDATA"] = prev_appdata

    def test_gold_move_sfx_asset_and_authenticated_http_route(self):
        import ssl
        import urllib.error
        import urllib.request
        from assets import SFX_GOLD_MOVE_PATH, WEBAPP_PHONE_CONTROLLER_HTML_PATH
        from sensor.phone_controller import (
            GOLD_MOVE_RUMBLE_THRESHOLD,
            GOLD_MOVE_SFX_OFFSET_S,
            PhoneControllerServer,
            load_gold_move_sfx_bytes,
        )

        self.assertTrue(SFX_GOLD_MOVE_PATH.is_file())
        sfx_bytes = load_gold_move_sfx_bytes()
        self.assertIsNotNone(sfx_bytes)
        self.assertGreater(len(sfx_bytes), 1000)
        # Empirically calibrated: normal rumble=52 < threshold(100) <= Gold Move rumble=127
        self.assertGreater(GOLD_MOVE_RUMBLE_THRESHOLD, 52)
        self.assertLessEqual(GOLD_MOVE_RUMBLE_THRESHOLD, 127)
        self.assertAlmostEqual(GOLD_MOVE_SFX_OFFSET_S, 2.3, places=2)

        html_src = WEBAPP_PHONE_CONTROLLER_HTML_PATH.read_text(encoding="utf-8")
        for token_name in (
            "__GOLD_SFX_MP3_B64__",
            "ensureGoldAudioElement",
            "unlockGoldMoveAudio",
            "playGoldMoveSfx",
            "goldRumbleThreshold",
            "goldSfxOffsetSec",
        ):
            self.assertIn(token_name, html_src)

        srv = PhoneControllerServer(port=0)
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
        try:
            scheme = "https" if srv._ssl_ctx is not None else "http"
            ssl_ctx = ssl._create_unverified_context() if scheme == "https" else None

            # Unauthenticated request must return 403
            url_bad = f"{scheme}://127.0.0.1:{srv.actual_port}/sfx/gold-move.mp3"
            with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                urllib.request.urlopen(url_bad, timeout=3.0, context=ssl_ctx)
            self.assertEqual(ctx_err.exception.code, 403)

            # Authenticated request with pairing token must return 200 + audio/mpeg + exact SFX bytes
            url_ok = f"{scheme}://127.0.0.1:{srv.actual_port}/sfx/gold-move.mp3?t={srv.session_token}"
            with urllib.request.urlopen(url_ok, timeout=3.0, context=ssl_ctx) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "audio/mpeg")
                body = resp.read()
                self.assertEqual(body, sfx_bytes)
        finally:
            srv.stop()

    def test_passive_phone_imu_observer_and_synchronized_telemetry_csv(self):
        import tempfile
        from sensor.phone_controller import PhoneControllerServer
        from sensor.session_logger import SessionLogger

        srv = PhoneControllerServer(port=0)
        srv._psmove_streaming = False
        srv.slots[0].client_device_name = "iPhone Test"

        observed = []
        srv.set_imu_observer(
            lambda slot_idx, dev, acc, gyro, hz, btns: observed.append((slot_idx, dev, acc, gyro, hz, dict(btns)))
        )

        srv._process_client_message(
            {"t": "imu", "ax": 0.25, "ay": 1.10, "az": -0.15, "gx": 0.5, "gy": -0.3, "gz": 0.2, "b": {"cross": True}},
            slot_idx=0,
        )
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0], 0)
        self.assertEqual(observed[0][1], "iPhone Test")
        self.assertTrue(observed[0][5].get("cross"))

        with tempfile.TemporaryDirectory() as td:
            logger = SessionLogger(logs_dir=td)
            logger.initialize(wipe_old_logs=False, backup_previous=False)
            try:
                logger.start_telemetry_tracking(source="camera", song_name="SyncTest")
                epoch = logger._telemetry_start_ts_ms
                logger.start_phone_telemetry_tracking(device_name="iPhone Test")

                ts_sample = epoch + 500
                logger.record_telemetry_sample(ts_ms=ts_sample, source="camera", speed_mps=1.25)
                logger.record_phone_telemetry_sample(
                    ts_ms=ts_sample,
                    slot_idx=0,
                    device_name="iPhone Test",
                    ax=0.25,
                    ay=1.10,
                    az=-0.15,
                    gx=0.5,
                    gy=-0.3,
                    gz=0.2,
                    hz=60.0,
                    buttons="cross",
                )
                logger.stop_telemetry_tracking()

                cam_lines = logger.telemetry_csv_path.read_text(encoding="utf-8").strip().splitlines()
                ph_lines = logger.phone_telemetry_csv_path.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(cam_lines), 2)
                self.assertEqual(len(ph_lines), 2)
                # Both CSVs must share the exact same timestamp_ms and rel_time_s (0.500)
                self.assertTrue(cam_lines[1].startswith(f"{ts_sample},0.500,"))
                self.assertTrue(ph_lines[1].startswith(f"{ts_sample},0.500,0,iPhone Test,"))
            finally:
                logger.close()


if __name__ == "__main__":
    unittest.main()
