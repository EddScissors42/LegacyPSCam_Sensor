"""
Regression tests for tracking recovery, controller/phone connections, updater and UI reliability.
All inputs are synthetic: no camera, controller, game or external network is used.
"""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from skalitz.engine.player_slot import PlayerSlotState
from skalitz.vision.body_mask import extract_joints_2d

from tests._platform import windows_only

_BASE = {
    0: (0, -.62, -.1), 7: (.07, -.62, 0), 8: (-.07, -.62, 0), 11: (.18, -.48, 0), 12: (-.18, -.48, 0),
    13: (.24, -.22, 0), 14: (-.24, -.22, 0), 15: (.30, .02, -.02), 16: (-.30, .02, -.02),
    23: (.1, 0, 0), 24: (-.1, 0, 0), 25: (.11, .42, 0), 26: (-.11, .42, 0), 27: (.11, .82, 0), 28: (-.11, .82, 0),
    29: (.11, .86, .03), 30: (-.11, .86, .03), 31: (.13, .88, -.12), 32: (-.13, .88, -.12),
}
for _dst, _src in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (9, 0), (10, 0)):
    _BASE[_dst] = _BASE[_src]
_MIRROR = {a: b for p in ((7, 8), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24),
                          (25, 26), (27, 28), (29, 30), (31, 32)) for a, b in (p, p[::-1])}
_SQUAT = {25: (.25, .1, -.25), 26: (-.25, .1, -.25), 27: (.11, .45, 0), 28: (-.11, .45, 0),
          31: (.13, .5, -.12), 32: (-.13, .5, -.12)}
_BOW = {0: (0, -.15, -.55), 7: (.07, -.15, -.5), 8: (-.07, -.15, -.5), 11: (.18, -.12, -.46), 12: (-.18, -.12, -.46),
        13: (.2, .1, -.5), 14: (-.2, .1, -.5), 15: (.2, .33, -.5), 16: (-.2, .33, -.5)}
_FRAME = np.full((480, 640, 3), 90, np.uint8)


def _pose(over=None, *, cx=.5, hip_y=.55, per_m=.40, flip=False):
    """Synthetic MediaPipe (world, normalized) landmarks of an unmirrored 4:3 frame."""
    pts = {**_BASE, **(over or {})}
    for elbow, wrist, ids in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
        e, w = np.array(pts[elbow], float), np.array(pts[wrist], float)
        tip = tuple(w + (w - e) / max(1e-6, np.linalg.norm(w - e)) * .09)
        pts.update(dict.fromkeys(ids, tip))
    if flip:
        pts = {i: pts[_MIRROR.get(i, i)] for i in pts}
    world, norm = [], []
    for i in range(33):
        x, y, z = pts[i]
        world.append(SimpleNamespace(x=x, y=y, z=z, visibility=.95, presence=.95))
        norm.append(SimpleNamespace(x=cx + x * per_m * .75, y=hip_y + y * per_m, z=z, visibility=.95, presence=.95))
    return world, norm


def _slot(idx=0):
    return PlayerSlotState(idx, .75, 1.75, {
        "camera_mode": "webcam", "baseline_z_m": 2.2, "depth_gain": .78, "hip_height_m": 1.0,
    })


def _step(slot, pose, dt=1 / 30, multi=False):
    world, norm = pose
    return slot.process_detection(
        world_lm=world, norm_lm=norm, seg_mask_obj=None, frame_bgr=_FRAME, frame_left=None, stereo_engine=None,
        stereo_mode="disabled", extract_joints_2d_fn=extract_joints_2d, build_body_mask_fn=lambda *a: None,
        dt_infer=dt, w=640, h=480, multi_player_mode=multi, segmentation_mode="geometric",
    ).kinect_joints


def _swing(t, hz=1.2):
    a = math.sin(2 * math.pi * hz * t)
    return _pose({13: (.36, -.42 - .10 * a, -.05), 15: (.46, -.46 - .32 * a, -.1)})


class TestTrackingRecovery(unittest.TestCase):
    def test_arms_recover_after_acquisition_with_flipped_labels(self):
        slot = _slot()
        for _ in range(10):
            _step(slot, _pose(flip=True))
        for _ in range(30):
            j = _step(slot, _pose())
        self.assertLess(j[6][0], j[10][0])
        self.assertLess(j[5][0], j[9][0])

    def test_single_frame_arm_swap_glitch_is_still_corrected(self):
        slot = _slot()
        for _ in range(60):
            _step(slot, _pose())
        j = _step(slot, _pose({13: _BASE[14], 15: _BASE[16], 14: _BASE[13], 16: _BASE[15]}))
        self.assertLess(j[6][0], j[10][0])

    def test_checkerboard_hold_ticks_do_not_lag_or_consume_the_dropout_budget(self):
        def run(checkerboard):
            slot, out = _slot(), []
            for k in range(300):
                if checkerboard and k % 2:
                    frame = slot.handle_missing(1 / 60, 640, 480, is_two_player=True, is_staggered_hold=True)
                    self.assertIsNotNone(frame)
                    self.assertFalse(slot.person_lock.coasting.coasting_active)
                    self.assertEqual(slot.person_lock.coasting.coasting_elapsed_s, 0.0)
                else:
                    j = _step(slot, _swing(k / 60, 2.0), 1 / 60, multi=True)
                    if k > 120 and not k % 2:
                        out.append(j[6][:3])
            return np.array(out)

        err = np.linalg.norm(run(True) - run(False), axis=1)
        self.assertLess(float(err.mean()), 0.06)

    def test_fast_swing_recovers_quickly_after_short_dropout(self):
        def run(missed):
            slot, out = _slot(), []
            for k in range(180):
                if missed and 122 <= k < 126:
                    out.append(slot.handle_missing(1 / 60, 640, 480).kinect_joints[6][:3])
                else:
                    out.append(_step(slot, _swing(k / 60), 1 / 60)[6][:3])
            return np.array(out)

        err = np.linalg.norm(run(True) - run(False), axis=1)
        self.assertLess(float(err[129:].max()), 0.05)  # within 4 frames of the return

    def test_reacquiring_in_a_squat_keeps_the_standing_reference(self):
        slot = _slot()
        squat = _pose(_SQUAT, hip_y=.70)
        for _ in range(90):
            _step(slot, _pose())
        for _ in range(30):
            before = _step(slot, squat)[0][1]
        for _ in range(12):
            slot.handle_missing(1 / 30, 640, 480)
        for _ in range(30):
            after = _step(slot, squat)[0][1]
        self.assertAlmostEqual(before, after, delta=0.03)
        for _ in range(60):
            stand = _step(slot, _pose())[0][1]
        self.assertAlmostEqual(stand, 1.0, delta=0.03)

    def test_held_squat_is_not_absorbed_but_new_standing_spot_is(self):
        slot = _slot()
        for _ in range(90):
            _step(slot, _pose(hip_y=.60))
        for _ in range(300):
            squat_y = _step(slot, _pose(_SQUAT, hip_y=.75))[0][1]
        self.assertLess(squat_y, 0.75)
        for _ in range(240):
            stand_y = _step(slot, _pose(hip_y=.50))[0][1]  # stepped back, camera above hip height
        self.assertAlmostEqual(stand_y, 1.0, delta=0.03)

    def test_head_follows_body_depth_and_bow_does_not_push_the_dancer_away(self):
        slot = _slot()
        for _ in range(60):
            _step(slot, _pose())
        for k in range(30):
            j = _step(slot, _pose(per_m=.40 - .08 * k / 30))
            self.assertLess(abs(j[3][2] - j[0][2]), 0.20)

        slot = _slot()
        for _ in range(90):
            z0 = _step(slot, _pose())[0][2]
        for _ in range(90):
            z1 = _step(slot, _pose(_BOW))[0][2]
        self.assertLess(z1 - z0, 0.25)

    def test_saved_pose_survives_repeated_transient_resets(self):
        slot = _slot()
        for _ in range(30):
            _step(slot, _pose())
        for _ in range(30):
            slot.handle_missing(1 / 30, 640, 480)
        self.assertIsNotNone(slot.smoother._reacquire_from_joints)
        slot.smoother.reset()
        self.assertIsNone(slot.smoother._reacquire_from_joints)

    def test_single_detection_overlap_updates_per_slot_crowding(self):
        from skalitz.vision.player_reid import MultiPlayerAssociator

        assoc, slots = MultiPlayerAssociator(2), [_slot(0), _slot(1)]
        for k in range(40):
            assoc.match(slots, [_pose(cx=.25)[1], _pose(cx=.75)[1]], _FRAME, dt=1 / 30, now=k / 30)
        slots[0].identity_profile.cx, slots[1].identity_profile.cx = .40, .60
        _, crowded = assoc.match(slots, [_pose(cx=.45)[1]], _FRAME, dt=1 / 30, now=41 / 30)
        self.assertTrue(crowded)
        self.assertEqual(assoc.last_crowded_slots, [True, True])


class _FakeHidKernel:
    """Feeds HID reports to DS4Controller; `None` from `report(i)` is a 200 ms read timeout."""

    def __init__(self, ctrl, report, count):
        self.ctrl, self.report, self.count, self.i, self.cur = ctrl, report, count, 0, None

    def ReadFile(self, _h, buf, _ln, br, _ov):
        self.i += 1
        if self.i > self.count:
            self.ctrl._stop_event.set()
        self.cur = self.report(self.i)
        if self.cur is None:
            return 0
        time.sleep(0.002)
        ctypes.memmove(buf, self.cur, len(self.cur))
        br._obj.value = len(self.cur)
        return 1

    def __getattr__(self, _name):
        return lambda *a: 1


def _dualsense_report(bluetooth, seq):
    base = 2 if bluetooth else 1
    r = bytearray(78 if bluetooth else 64)
    r[0] = 0x31 if bluetooth else 0x01
    r[base:base + 4] = b"\x80" * 4
    r[base + 6] = seq & 0xFF  # sequence counter, misread as buttons by the DS4 layout
    r[base + 7] = 0x08 | 0x20  # D-pad released + Cross
    struct.pack_into("<hhhhhh", r, base + 15, 5, 5, 5, 0, 8192, 0)
    return bytes(r)


class TestControllerConnections(unittest.TestCase):
    def _run_reports(self, report, count):
        import sensor.ds4_controller as ds4

        writes = []
        bridge = mock.MagicMock()
        bridge.write_state.side_effect = lambda **kw: writes.append(kw)
        ctrl = ds4.DS4Controller()
        ctrl._handle = ctrl._read_event = 1
        ctrl._input_len = 78  # the fake ReadFile copies whole Bluetooth reports
        ctrl._device_path = r"\\?\hid#vid_054c&pid_0ce6"
        ctrl.is_usb, ctrl._psmove_streaming, ctrl.sync_lightbar = True, True, False
        kernel = _FakeHidKernel(ctrl, report, count)
        with (
            mock.patch.object(ds4, "_kernel32", kernel),
            mock.patch.object(ds4, "get_psmove_bridge", return_value=bridge),
            mock.patch.object(ctrl, "_send_output_report", return_value=True),
            mock.patch.object(ctrl, "_activate_operational_mode"),
            mock.patch.object(ctrl, "_handle_button_press"),
        ):
            ctrl._run_worker_poll_loop()
        ctrl._handle = None
        return ctrl, writes

    def test_dualsense_layout_usb_and_bluetooth(self):
        for bluetooth in (False, True):
            with self.subTest(bluetooth=bluetooth):
                ctrl, writes = self._run_reports(lambda i, bt=bluetooth: _dualsense_report(bt, i), 40)
                self.assertEqual([b for b, v in ctrl.state.buttons.items() if v], ["cross"])
                self.assertAlmostEqual(abs(ctrl.state.accel_g[1]), 1.0, delta=0.05)
                self.assertEqual(len({w["buttons_mask"] for w in writes}), 1)

    def test_auto_reconnect_backs_off_and_resumes_streaming(self):
        from sensor.tracking_session import _DS4AutoReconnect

        now = [100.0]
        ds4 = mock.MagicMock(is_connected=False, permissive_mode=False)
        ds4.connect.return_value = False
        rc = _DS4AutoReconnect(ds4, clock=lambda: now[0])
        started = []
        for _ in range(200):  # 20 s in 100 ms ticks
            if rc.poll():
                started.append(round(now[0] - 100.0, 1))
                rc._thread.join()
            now[0] += 0.1
        self.assertEqual(len(started), 5)
        self.assertLess(started[1], 1.3)
        ds4.set_psmove_streaming.assert_not_called()

        ds4.connect.return_value = True
        now[0] += 10
        self.assertTrue(rc.poll())
        rc._thread.join()
        ds4.set_psmove_streaming.assert_called_once_with(True)
        rc.close()
        now[0] += 60
        self.assertFalse(rc.poll())


def _serve(server):
    """Loopback-only plain listener on an ephemeral port."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    s.settimeout(0.5)
    server._server_sock, server.running, server._ssl_ctx = s, True, None
    server.actual_port = s.getsockname()[1]
    server._accept_thread = threading.Thread(target=server._accept_loop, daemon=True)
    server._accept_thread.start()


def _request(server, path, ws=False):
    c = socket.create_connection(("127.0.0.1", server.actual_port), 5)
    c.settimeout(5)
    up = ""
    if ws:
        key = base64.b64encode(os.urandom(16)).decode()
        up = f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
    c.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\n{up}\r\n".encode())
    return c


def _read_all(conn):
    data = b""
    try:
        while chunk := conn.recv(4096):
            data += chunk
    except OSError:
        pass
    conn.close()
    return data


def _ws_text(payload):
    raw, m = json.dumps(payload).encode(), os.urandom(4)
    return bytes([0x81, 0x80 | len(raw)]) + m + bytes(b ^ m[i & 3] for i, b in enumerate(raw))


class TestPhoneConnections(unittest.TestCase):
    def test_phone_gyro_is_zeroed_when_imu_packets_stop(self):
        from sensor.phone_controller import PhoneControllerServer
        from sensor.psmove_shared_memory import PSMoveSharedMemory

        shm = {i: PSMoveSharedMemory(f"Local\\TestStaleGyro_{os.getpid()}_{i}") for i in range(4)}
        srv = PhoneControllerServer(0)
        conn = None
        try:
            _serve(srv)
            srv.start_psmove_streaming(shm_map=shm)
            conn = _request(srv, f"/ws?t={srv.session_token}&cid=a", ws=True)
            for _ in range(30):
                conn.sendall(_ws_text({"t": "imu", "ax": 0, "ay": 1, "az": 0, "gx": 0, "gy": 6.0, "gz": 0}))
                time.sleep(0.01)
            self.assertTrue(any(shm[0].read_sensor_state()["gyro_counts"]))
            deadline = time.monotonic() + 3.0
            while any(shm[0].read_sensor_state()["gyro_counts"]) and time.monotonic() < deadline:
                time.sleep(0.02)
            state = shm[0].read_sensor_state()
            self.assertEqual(tuple(state["gyro_counts"]), (0, 0, 0))
            self.assertTrue(state["active"])
        finally:
            if conn is not None:
                conn.close()
            srv.stop()
            for s in shm.values():
                s.close()

    def test_webapp_stale_tab_does_not_lock_out_valid_token_and_gets_4403(self):
        from sensor.phone_webapp import PhoneWebAppServer

        srv = PhoneWebAppServer(0)
        try:
            _serve(srv)
            reply = _read_all(_request(srv, "/ws?t=OLD&cid=a", ws=True))
            self.assertIn(b"101 Switching", reply)
            self.assertIn(b"\x88", reply.split(b"\r\n\r\n", 1)[1][:1])
            self.assertIn(struct.pack("!H", 4403), reply)
            self.assertFalse(any(s.reserved or s.is_client_connected for s in srv.slots))
            for _ in range(12):
                _read_all(_request(srv, "/ws?t=OLD&cid=a", ws=True))
            self.assertIn(b"429", _read_all(_request(srv, "/?t=OLD")))
            self.assertIn(b"200 OK", _read_all(_request(srv, f"/?t={srv.session_token}")))
        finally:
            srv.stop()

    def test_stopping_a_retrying_legacylab_client_does_not_block(self):
        import sensor.legacylab_bridge as bridge

        with mock.patch.object(
            bridge.LegacyLabPhoneClient, "_connect_and_upgrade", side_effect=ConnectionError("offline")
        ):
            client = bridge.LegacyLabPhoneClient()
            client.start()
            time.sleep(0.1)  # now inside the 1.5 s retry wait
            thread = client._thread
            t0 = time.perf_counter()
            client.stop(wait=False)
            self.assertLess(time.perf_counter() - t0, 0.2)
            thread.join(1.0)
            self.assertFalse(thread.is_alive())


class TestUpdaterAndConfig(unittest.TestCase):
    @windows_only("auto-updater PowerShell helper")
    def test_helper_script_is_readable_by_windows_powershell_on_accented_paths(self):
        import sensor.auto_updater as au

        with tempfile.TemporaryDirectory(prefix="atualização_") as td:
            root = Path(td)
            exe = root / "LegacyPSCam.exe"
            exe.write_bytes(b"MZ")
            for mode in ("onefile", "onedir"):
                with self.subTest(mode=mode), mock.patch.object(subprocess, "Popen") as popen:
                    staged = au.StagedUpdate("v9", mode, root / "new", "0" * 64, root / f"stage_{mode}", "0" * 64)
                    self.assertTrue(au.launch_update_helper(staged, exe, 999999, log_path=root / "u.log"))
                    script = Path(popen.call_args.args[0][-1]).read_bytes()
                    self.assertTrue(script.startswith(b"\xef\xbb\xbf"))
                    text = script.decode("utf-8-sig")
                    self.assertIn("atualização_", text)
                    # A failed swap must bring the previous version back
                    self.assertIn("Start-Process", text.split("} catch {", 1)[1])

    def test_webcam_index_sanitizing_and_cli_precedence(self):
        from sensor.config_manager import ConfigManager

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config.json"
            path.write_text(json.dumps({"webcam_index": "bad", "camera_index": 2}), encoding="utf-8")
            cfg = ConfigManager(config_path=path)
            self.assertEqual(cfg.get("webcam_index"), -1)
            cfg.set("webcam_index", 3)
            cfg.apply_cli_overrides({"camera_index": 1})
            self.assertEqual(cfg.get("webcam_index"), 1)
            self.assertTrue(cfg.save())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["webcam_index"], 3)


class TestUiReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from sensor.config_manager import DEFAULT_CONFIG
        from ui.gui_qt import LegacySensorQtGUI

        cls.app = QApplication.instance() or QApplication([])
        cls._tmp = tempfile.TemporaryDirectory(prefix="legacy_ui_rel_")
        cls.addClassCleanup(cls._tmp.cleanup)
        env = mock.patch.dict(os.environ, {"APPDATA": cls._tmp.name})
        env.start()
        cls.addClassCleanup(env.stop)
        cfg_dir = Path(cls._tmp.name) / "LegacyPSCam_Sensor"
        cfg_dir.mkdir()
        seed = {**DEFAULT_CONFIG, "camera_mode": "webcam", "phone_cam_port": 0, "phone_ctrl_port": 0}
        (cfg_dir / "config.json").write_text(json.dumps(seed), encoding="utf-8")
        cls.win = LegacySensorQtGUI(auto_discover=False)
        cls.addClassCleanup(cls.win.close)

    def test_driver_install_result_reaches_the_ui_thread(self):
        from sensor.ps4_backend.driver_installer import PS4DriverInstaller

        result = {"ok": False, "code": "error", "message": "boom"}
        with (
            mock.patch("ui.mixins.camera_handlers.QMessageBox") as box,
            mock.patch.object(PS4DriverInstaller, "install_or_repair_driver_detailed", return_value=result),
        ):
            self.win._install_ps4_driver_async()
            deadline = time.monotonic() + 5.0
            while self.win._is_installing_ps4_driver and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            box.warning.assert_called_once()
        self.assertFalse(self.win._is_installing_ps4_driver)

    def test_phone_watchdog_only_applies_to_a_phone_session(self):
        win = self.win
        win.is_tracking_active = True
        try:
            for session_mode, expected in (("webcam", False), ("phone_cam", True)):
                win._tracking_session_mode = session_mode
                win.cfg["camera_mode"] = "phone_cam"  # the user is only looking at the phone card
                win._last_phone_cam_conn = False
                win._phone_cam_dc_since = time.monotonic() - 10.0
                with (
                    mock.patch.object(win.controller.session, "stop_tracking") as stop,
                    mock.patch.object(win.controller.devices, "get_phone_cam_status", return_value={}),
                ):
                    win._update_phone_cam_status()
                self.assertEqual(stop.called, expected, session_mode)
        finally:
            win.is_tracking_active = False
            win._tracking_session_mode = None
            win.cfg["camera_mode"] = "webcam"

    def test_failed_update_launch_keeps_the_app_running(self):
        ctrl = self.win.controller
        for launched in (False, True):
            with (
                mock.patch("sensor.auto_updater.launch_update_helper", return_value=launched),
                mock.patch.object(ctrl, "cleanup") as cleanup,
            ):
                self.assertEqual(ctrl.apply_staged_update(object()), launched)
                self.assertEqual(cleanup.called, launched)

    def test_cards_work_from_the_keyboard(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        card, hits = self.win.card_webcam, []
        card.clicked.connect(lambda *_: hits.append(1))
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            QTest.keyClick(card, key)
        self.assertEqual(len(hits), 2)
        self.assertTrue(card.focusPolicy() & Qt.FocusPolicy.TabFocus)
        self.assertTrue(card.accessibleName())
        self.assertTrue(self.win.chk_hud.accessibleName())

    def test_scroll_containers_use_scoped_stylesheets(self):
        from PySide6.QtWidgets import QScrollArea

        for area in self.win.findChildren(QScrollArea):
            for widget in (area.viewport(), area.widget()):
                css = widget.styleSheet().strip() if widget is not None else ""
                if css:
                    self.assertIn("{", css, f"unscoped stylesheet would cascade to children: {css}")


if __name__ == "__main__":
    unittest.main()


class TestCameraHandoffAndInferenceWidth(unittest.TestCase):
    """Webcam opened only once at session start, and no inference-width flapping when a game shares the CPU."""

    @staticmethod
    def _tracker():
        import skalitz.engine.tracker as trk

        with mock.patch.object(trk.PoseTracker, "_init_detector", lambda self: None):
            return trk.PoseTracker(cfg={"camera_mode": "webcam", "max_players": 1})

    def test_session_adopts_a_warmup_still_opening_the_webcam(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from sensor.config_manager import ConfigManager
        from ui.controllers import CameraController, SessionController
        import ui.controllers.camera_controller as cc

        _ = QApplication.instance() or QApplication([])
        opened = []

        class _SlowCamera:
            """Media Foundation takes about 3 s to open a webcam; scaled down here."""
            def __init__(self, **kw):
                time.sleep(0.6)
                self.running, self.released = True, False
                opened.append(self)

            def is_compatible(self, **kw):
                return True

            def release(self):
                self.released, self.running = True, False

        with tempfile.TemporaryDirectory(prefix="legacy_handoff_") as td, \
                mock.patch.object(cc, "LatestFrameCamera", _SlowCamera):
            cfg_mgr = ConfigManager(config_path=Path(td) / "config.json")
            cfg_mgr.set("camera_mode", "webcam")
            cfg_mgr.set("webcam_index", 0)
            cam_ctrl = CameraController(cfg_mgr)
            cam_ctrl.camera_list = [SimpleNamespace(index=0, is_pscam=False, name="Webcam")]
            cam_ctrl.start_warmup_async()
            time.sleep(0.1)
            self.assertIsNone(cam_ctrl.take_prewarmed_camera(wait_s=0.0))   # still opening
            cam_ctrl.set_tracking_active(True)                               # the player pressed Start

            seen = {}
            sess = SessionController(cfg_mgr)
            with mock.patch(
                "ui.controllers.session_controller.tracking_session.run_tracking_session",
                side_effect=lambda cfg, stop_event=None, prewarmed_camera=None, headless=False: seen.setdefault("cam", prewarmed_camera),
            ):
                done = threading.Event()
                sess.start_tracking(
                    prewarmed_provider=lambda: cam_ctrl.take_prewarmed_camera(wait_s=5.0),
                    on_finished=lambda ok, err: done.set(),
                )
                self.assertTrue(done.wait(5.0))
            self.assertEqual(len(opened), 1)
            self.assertIs(seen["cam"], opened[0])
            self.assertFalse(opened[0].released)
            cam_ctrl.set_closing(True)

    def test_inference_width_settles_when_a_game_shares_the_cpu(self):
        import random
        import skalitz.engine.tracker as trk

        with mock.patch.object(trk.PoseTracker, "_init_detector", lambda self: None):
            tracker = trk.PoseTracker(cfg={"camera_mode": "pscam", "max_players": 1})
        tracker._target_fps, tracker._source_width = 60, 1280
        cost = {640: 36.0, 480: 32.0, 384: 21.0}   # ms per frame, as logged with Legacy Lab open
        clock, rng, changes, prev = [0.0], random.Random(1), 0, None
        with mock.patch.object(trk.time, "perf_counter", lambda: clock[0]):
            for i in range(240 * 60):
                clock[0] = i / 60
                width = trk.PoseTracker._ADAPTIVE_WIDTH_TIERS[tracker._adaptive_tier_idx]
                new = tracker._update_adaptive_infer_width(cost[width] * rng.uniform(0.8, 1.25))
                changes += prev is not None and new != prev
                prev = new
        self.assertLess(changes, 30)   # previously about 490 changes in these 4 minutes
        self.assertEqual(prev, 384)

    def test_inference_width_step_that_saves_no_time_is_undone(self):
        # Measured 2026-12-20 on an i5-1334U with Legacy Lab open: about 40 ms at every width,
        # because MediaPipe runs its landmark model on a fixed-size crop. Shrinking only loses detail.
        import random
        import skalitz.engine.tracker as trk

        tracker = self._tracker()
        tracker._target_fps, tracker._source_width = 30, 1280
        clock, widths = [0.0], []
        rng = random.Random(4)
        with mock.patch.object(trk.time, "perf_counter", lambda: clock[0]):
            for i in range(240 * 30):
                clock[0] = i / 30
                widths.append(tracker._update_adaptive_infer_width(40.0 * rng.uniform(0.9, 1.1)))
        self.assertEqual(widths[-1], 640)
        self.assertGreater(widths.count(640) / len(widths), 0.95)
        self.assertLessEqual(min(widths), 480)   # tried one step, never walked down to 320

    def test_inference_width_step_that_saves_time_is_kept(self):
        tracker = self._tracker()
        tracker._target_fps, tracker._source_width = 30, 1280
        cost = {640: 40.0, 480: 30.0, 384: 24.0, 320: 21.0}
        width = 640
        for _ in range(600):
            width = tracker._update_adaptive_infer_width(cost[width])
        self.assertEqual(width, 480)

    def test_inference_width_still_recovers_when_the_load_goes_away(self):
        import skalitz.engine.tracker as trk

        with mock.patch.object(trk.PoseTracker, "_init_detector", lambda self: None):
            tracker = trk.PoseTracker(cfg={"camera_mode": "pscam", "max_players": 1})
        tracker._target_fps, tracker._source_width = 60, 1280
        clock = [0.0]
        with mock.patch.object(trk.time, "perf_counter", lambda: clock[0]):
            for i in range(120 * 60):
                clock[0] = i / 60
                busy = 10 <= clock[0] < 30
                tracker._update_adaptive_infer_width(40.0 if busy else 12.0)
        self.assertEqual(tracker._adaptive_tier_idx, 0)
