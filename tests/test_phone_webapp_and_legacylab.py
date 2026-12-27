"""
Unit tests for Experimental Unified Phone WebApp (`webapp/server.py`) and
Native Legacy Lab WebSocket Controller Bridge (`webapp/legacylab_bridge.py`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
import unittest
import urllib.error
import urllib.request

from webapp import PHONE_WEBAPP_HTML_PATH as WEBAPP_PHONE_WEBAPP_HTML_PATH
from webapp.legacylab_bridge import (
    LEGACYLAB_WS_PATH,
    LEGACYLAB_WS_PROTOCOL,
    LegacyLabPhoneClient,
)
from webapp.server import PhoneWebAppServer, _WebAppPoseFilter


_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _ws_pack_server(opcode: int, payload: bytes) -> bytes:
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        hdr.append(n)
    elif n < 65536:
        hdr.append(126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(127)
        hdr.extend(struct.pack("!Q", n))
    return bytes(hdr) + payload


def _ws_read_client_frame(conn: socket.socket):
    def rx(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = conn.recv(n - len(buf))
            if not c:
                return b""
            buf.extend(c)
        return bytes(buf)

    h = rx(2)
    if len(h) < 2:
        return None, b""
    op = h[0] & 0x0F
    masked = bool(h[1] & 0x80)
    ln = h[1] & 0x7F
    if ln == 126:
        ln = struct.unpack("!H", rx(2))[0]
    elif ln == 127:
        ln = struct.unpack("!Q", rx(8))[0]
    mask = rx(4) if masked else b""
    p = rx(ln) if ln > 0 else b""
    if masked and mask:
        p = bytes(b ^ mask[i & 3] for i, b in enumerate(p))
    return op, p


class _MockLegacyLabServer:
    """Minimal local RFC 6455 mock replicating Legacy Lab.exe's phone protocol."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.sock.settimeout(0.5)
        self.port = self.sock.getsockname()[1]
        self.running = True
        self.received_json = []
        self.received_pongs = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while self.running:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(3.0)
            req = b""
            while b"\r\n\r\n" not in req:
                c = conn.recv(4096)
                if not c:
                    return
                req += c
            text = req.decode("utf-8", errors="ignore")
            if LEGACYLAB_WS_PATH not in text:
                conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                return
            ws_key = ""
            for ln in text.split("\r\n"):
                if ln.lower().startswith("sec-websocket-key:"):
                    ws_key = ln.split(":", 1)[1].strip()
            acc = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode()).digest()).decode()
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {acc}\r\n"
                    f"Sec-WebSocket-Protocol: {LEGACYLAB_WS_PROTOCOL}\r\n\r\n"
                ).encode()
            )
            while self.running:
                op, payload = _ws_read_client_frame(conn)
                if op is None or op == 0x08:
                    break
                if op == 0x0A:
                    self.received_pongs.append(payload)
                    continue
                if op == 0x01:
                    obj = json.loads(payload.decode("utf-8"))
                    self.received_json.append(obj)
                    root = obj.get("root", {})
                    cls = root.get("__class", "")
                    if cls == "JD_PhoneDataCmdHandshakeHello":
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_PhoneDataCmdHandshakeContinue",
                            "jdVersion": "jd2021",
                            "protocolVersion": 4,
                            "phoneID": 7,
                            "platformName": "win32",
                            "consoleName": "MOCK_PC",
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x09, b"PING_MSG#1\x00"))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_PhoneDataCmdSyncStart",
                            "phoneID": 7,
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_ProfilePhoneUiData",
                            "name": "TestDancer",
                            "playerId": 0,
                            "color": [0.0, 0.5, 1.0, 1.0],
                            "image": "/resources/images/test/avatar.png",
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_InputCollectionPhoneData",
                            "availableInput": {
                                "DOWN": json.dumps({"root": {"__class": "JD_Input_PhoneCommandData", "input": 2467711647}}),
                            },
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_CameraScoringSelection_ConsoleCommandData",
                            "open": 1,
                            "availability": 1,
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_PhoneUiSetupData",
                            "setupData": {
                                "__class": "JD_PhoneUiData",
                                "gameplaySetup": {
                                    "__class": "JD_PhoneUiData::JD_PhoneUiGameplay",
                                    "coachImage": "",
                                    "coachUrl": "/resources/images/4177019994/coach_real.ckd",
                                    "mapUrl": "/resources/images/3577824427/map_bg.ckd",
                                    "coachName": "Phea Nox",
                                },
                            },
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_PhoneDancerCard_ConsoleCommandData",
                            "name": "TestDancer",
                            "avatar": "/resources/images/test/avatar_cursor.tga",
                            "playerColor": 1,
                        }).encode()))
                        # JD_ProfilePhoneUiData with JD2021 avatar_phone.png must NOT overwrite coach_image
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_ProfilePhoneUiData",
                            "name": "TestDancer",
                            "playerId": 1,
                            "image": "/resources/images/3201665307/avatar_phone.png",
                        }).encode()))
                        conn.sendall(_ws_pack_server(0x01, json.dumps({
                            "__class": "JD_EnableAccelValuesSending_ConsoleCommandData",
                        }).encode()))
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        self.running = False
        try:
            self.sock.close()
        except Exception:
            pass


class TestPhoneWebAppAndLegacyLab(unittest.TestCase):
    def test_legacylab_bridge_full_handshake_ping_camera_selection_and_scoring(self):
        mock_srv = _MockLegacyLabServer()
        events = []
        client = LegacyLabPhoneClient(
            phone_name="UnitTest Phone",
            phone_uuid="unit-uuid-1",
            host="127.0.0.1",
            port=mock_srv.port,
            on_event=lambda ev: events.append(ev),
        )
        # Skip UDP :6000 discovery so test always targets our local mock server
        import webapp.legacylab_bridge as ll_mod
        orig_discover = ll_mod.discover_legacylab_server
        ll_mod.discover_legacylab_server = lambda *a, **kw: None
        try:
            client.start()
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline:
                snap = client.get_snapshot()
                if snap["handshake_done"] and snap["accel_enabled"] and snap["camera_selection_open"]:
                    break
                time.sleep(0.02)

            snap = client.get_snapshot()
            self.assertTrue(snap["handshake_done"])
            self.assertEqual(snap["phone_id"], 7)
            self.assertEqual(snap["console_name"], "MOCK_PC")
            self.assertEqual(snap["profile"]["name"], "TestDancer")
            self.assertEqual(snap["coach_image"], "/resources/images/4177019994/coach_real.ckd")
            self.assertEqual(snap["song_bg"], "/resources/images/3577824427/map_bg.ckd")
            self.assertTrue(snap["camera_selection_open"])
            self.assertTrue(snap["accel_enabled"])

            # Verify PING -> PONG echo
            self.assertIn(b"PING_MSG#1\x00", mock_srv.received_pongs)

            # Dispatch cached nav command, direct shortcut StringIDs, accel sample, and Camera scoring mode selection
            self.assertTrue(client.send_nav_action("DOWN"))
            self.assertTrue(client.send_nav_action("SWEAT"))
            self.assertTrue(client.send_nav_action("GROUP"))
            self.assertTrue(client.send_nav_action("STICKERS"))
            self.assertTrue(client.send_nav_action("FILTERS"))
            self.assertTrue(client.send_nav_action("QUICKSWITCH"))
            self.assertTrue(client.send_nav_action("BACK"))
            self.assertTrue(client.send_accel_samples([(0.1, 1.0, -0.2)]))
            self.assertTrue(client.send_scoring_mode_change(camera_enabled=True))
            # Reject invalid camera pose array lengths
            self.assertFalse(client.send_camera_pose(1, 12.5, [0.0] * 10, [1.0] * 33, [0.5] * 66))
            # Send valid 33-landmark JD_PhoneCameraData (w[99], v[33], n[66])
            self.assertTrue(
                client.send_camera_pose(7, 13.4, [0.1] * 99, [0.9] * 33, [0.5] * 66)
            )

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                classes = [m.get("root", {}).get("__class") for m in mock_srv.received_json]
                inputs_sent = [
                    m.get("root", {}).get("input")
                    for m in mock_srv.received_json
                    if m.get("root", {}).get("__class") == "JD_Input_PhoneCommandData"
                ]
                if (
                    0xF7B9CB96 in inputs_sent
                    and 0x8252D95F in inputs_sent
                    and 0x7DC950B2 in inputs_sent
                    and 0x3D7BA1DF in inputs_sent
                    and 0x93ACE78C in inputs_sent
                    and "JD_PhoneScoringData" in classes
                    and "JD_ScoringModeChange_PhoneCommandData" in classes
                    and "JD_PhoneCameraData" in classes
                ):
                    break
                time.sleep(0.02)

            classes = [m.get("root", {}).get("__class") for m in mock_srv.received_json]
            inputs_sent = [
                m.get("root", {}).get("input")
                for m in mock_srv.received_json
                if m.get("root", {}).get("__class") == "JD_Input_PhoneCommandData"
            ]
            self.assertIn("JD_PhoneDataCmdHandshakeHello", classes)
            self.assertIn("JD_Input_PhoneCommandData", classes)
            self.assertIn(0xF7B9CB96, inputs_sent)  # SWEAT
            self.assertIn(0x8252D95F, inputs_sent)  # GROUP / Friends
            self.assertIn(0x7DC950B2, inputs_sent)  # STICKERS / Emoji
            self.assertIn(0x3D7BA1DF, inputs_sent)  # FILTERS / QUICKSWITCH (MENU_REWARD_FULLSCREEN)
            self.assertIn(0x93ACE78C, inputs_sent)  # BACK
            self.assertIn("JD_PhoneScoringData", classes)
            scoring_msgs = [
                m.get("root", {}).get("accelData")
                for m in mock_srv.received_json
                if m.get("root", {}).get("__class") == "JD_PhoneScoringData"
            ]
            self.assertEqual(scoring_msgs[-1], [[0.1, 1.0, -0.2]])
            self.assertIn("JD_ScoringModeChange_PhoneCommandData", classes)
            cam_msgs = [
                m.get("root", {})
                for m in mock_srv.received_json
                if m.get("root", {}).get("__class") == "JD_PhoneCameraData"
            ]
            self.assertEqual(len(cam_msgs), 1)
            self.assertEqual(cam_msgs[0]["seq"], 7)
            self.assertAlmostEqual(cam_msgs[0]["procMs"], 13.4, places=1)
            self.assertEqual(len(cam_msgs[0]["w"]), 99)
            self.assertEqual(len(cam_msgs[0]["v"]), 33)
            self.assertEqual(len(cam_msgs[0]["n"]), 66)
        finally:
            ll_mod.discover_legacylab_server = orig_discover
            client.stop()
            mock_srv.close()

    def test_phone_webapp_server_http_auth_and_html_asset(self):
        self.assertTrue(WEBAPP_PHONE_WEBAPP_HTML_PATH.is_file())
        srv = PhoneWebAppServer(port=0)
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
        try:
            self.assertIsNotNone(srv._ssl_ctx, "PhoneWebAppServer must serve HTTPS for iOS/Android sensors & camera")
            scheme = "https"
            ctx = ssl._create_unverified_context() if scheme == "https" else None

            # Unauthenticated request must return 403
            with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                urllib.request.urlopen(f"{scheme}://127.0.0.1:{srv.actual_port}/", timeout=3.0, context=ctx)
            self.assertEqual(err_ctx.exception.code, 403)

            # Authenticated request returns 200 with unified Phone WebApp HTML
            url_ok = f"{scheme}://127.0.0.1:{srv.actual_port}/?t={srv.session_token}"
            with urllib.request.urlopen(url_ok, timeout=3.0, context=ctx) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn("Choose Scoring Mode", body)
                self.assertIn("Camera Tracking", body)
                self.assertIn("Hand Controller", body)
                self.assertLess(body.index('id="btnChooseCamera"'), body.index('id="btnChooseHand"'))
                self.assertIn("Enable Tracking", body)
                self.assertIn("Pause Music", body)
                self.assertIn("pad-lock-glow", body)
                self.assertIn("padLockCoach", body)
                self.assertIn("pad-lock-pill", body)
                self.assertIn("PoseLandmarker", body)
                self.assertIn("cam_pose", body)
                self.assertIn("/models/pose_landmarker_full.task", body)
                self.assertNotIn("__TOKEN__", body)

            # Authenticated LAN model route serves bundled pose_landmarker_full.task
            model_url = f"{scheme}://127.0.0.1:{srv.actual_port}/models/pose_landmarker_full.task?t={srv.session_token}"
            with urllib.request.urlopen(model_url, timeout=5.0, context=ctx) as mresp:
                self.assertEqual(mresp.status, 200)
                mbytes = mresp.read()
                self.assertGreater(len(mbytes), 1_000_000)

            # Unauthenticated model request must return 403
            with self.assertRaises(urllib.error.HTTPError) as merr_ctx:
                urllib.request.urlopen(
                    f"{scheme}://127.0.0.1:{srv.actual_port}/models/pose_landmarker_full.task",
                    timeout=3.0,
                    context=ctx,
                )
            self.assertEqual(merr_ctx.exception.code, 403)

            st = srv.get_status()
            self.assertTrue(st["running"])
            self.assertEqual(st["max_slots"], 6)

            # Verify per-slot disconnect clears reserved slot cleanly
            srv.slots[0].reserved = True
            srv.slots[0].client_id = "test-cid"
            self.assertTrue(srv.disconnect_slot(0))
            self.assertFalse(srv.slots[0].reserved)
            self.assertFalse(srv.disconnect_slot(0))
        finally:
            srv.stop()

    def test_webapp_default_and_v6_migration(self):
        import tempfile
        from pathlib import Path
        from sensor.config_manager import ConfigManager, DEFAULT_CONFIG

        self.assertTrue(DEFAULT_CONFIG["webapp_controller_enabled"])
        self.assertEqual(DEFAULT_CONFIG["tracking_tuning_version"], 6)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            # Legacy v5 config with webapp_controller_enabled=False migrates once to True
            p.write_text(
                json.dumps({"tracking_tuning_version": 5, "webapp_controller_enabled": False}),
                encoding="utf-8",
            )
            cm = ConfigManager(config_path=p)
            self.assertTrue(cm.config["webapp_controller_enabled"])
            self.assertEqual(cm.config["tracking_tuning_version"], 6)

            # User explicitly re-enabling legacy phone modes (False at v6) must persist
            cm.config["webapp_controller_enabled"] = False
            cm.save()
            cm2 = ConfigManager(config_path=p)
            self.assertFalse(cm2.config["webapp_controller_enabled"])
            self.assertEqual(cm2.config["tracking_tuning_version"], 6)


class TestWebAppTrackingQuality(unittest.TestCase):
    """Regressions for laggy camera poses and dropped motion samples in the Phone WebApp."""

    @staticmethod
    def _frame(x: float, y: float, z: float):
        return [x, y, z] * 33

    def _settled_filter(self, fps: float = 30.0):
        flt = _WebAppPoseFilter()
        for k in range(10):
            flt.apply(self._frame(0.2, -0.4, -0.1), [0.9] * 33, 1.0 + k / fps)
        return flt, 1.0 + 9 / fps

    def test_fast_punches_arrive_within_three_frames(self):
        for target in ((0.75, -0.55, -0.1), (0.2, -0.4, -0.6)):  # sideways, towards the camera
            flt, t = self._settled_filter()
            for k in range(1, 4):
                out = flt.apply(self._frame(*target), [0.9] * 33, t + k / 30.0)
            self.assertLess(math.dist(out[45:48], target), 0.12)

    def test_single_frame_glitch_is_dropped(self):
        flt, t = self._settled_filter()
        rest = (0.2, -0.4, -0.1)
        for k, pos in enumerate((rest, (0.9, 0.2, 0.3), rest, rest), start=1):
            out = flt.apply(self._frame(*pos), [0.9] * 33, t + k / 30.0)
            self.assertLess(math.dist(out[45:48], rest), 0.02)

    def test_clock_restart_resets_filter(self):
        flt, _ = self._settled_filter()
        out = flt.apply(self._frame(0.5, 0.5, 0.5), [0.9] * 33, 0.01)
        self.assertEqual(out[45:48], [0.5, 0.5, 0.5])

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_imu_pacer_keeps_60hz_under_jitter(self):
        html = WEBAPP_PHONE_WEBAPP_HTML_PATH.read_text(encoding="utf-8")
        match = re.search(r"function createImuPacer.*?\n  }\n", html, re.S)
        self.assertIsNotNone(match)
        js = match.group(0) + """
        const rates = [60, 90, 120].map((hz) => {
          const pace = createImuPacer(1000 / 60);
          let n = 0;
          for (let i = 0; i < hz * 10; i++) {
            if (pace(Math.round(i * 1000 / hz + (i % 3 - 1) * 2), 0, 1, 0)) n++;
          }
          return n / 10;
        });
        console.log(JSON.stringify(rates));
        """
        res = subprocess.run([shutil.which("node"), "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)
        for rate in json.loads(res.stdout):
            self.assertAlmostEqual(rate, 60.0, delta=1.0)


class TestWebAppSessionSetupFailure(unittest.TestCase):
    """A phone session that fails before its read loop starts must give its slot back."""

    @staticmethod
    def _serve(srv: PhoneWebAppServer, cid: str) -> None:
        c1, c2 = socket.socketpair()
        try:
            srv._serve_websocket(c2, "127.0.0.1", cid, b"")
        except Exception:
            pass
        finally:
            c1.close()
            c2.close()

    def _assert_free(self, slot) -> None:
        self.assertIsNone(slot.client_sock)
        self.assertFalse(slot.is_client_connected)
        self.assertFalse(slot.reserved)
        self.assertEqual(slot.client_id, "")
        self.assertIsNone(slot.ll_client)
        self.assertIsNone(slot.ws_box.owner)

    def test_ensure_legacylab_client_error_releases_the_slot(self):
        from unittest import mock

        srv = PhoneWebAppServer(port=0)
        srv.running = True
        with mock.patch.object(srv, "_ensure_legacylab_client", side_effect=RuntimeError("boom")):
            for i in range(srv.MAX_SLOTS + 1):
                self._serve(srv, f"phone{i}")
        for slot in srv.slots:
            self._assert_free(slot)
        self.assertEqual(srv.get_status()["connected_count"], 0)

    def test_legacylab_client_start_error_drops_the_half_built_client(self):
        from unittest import mock

        srv = PhoneWebAppServer(port=0)
        srv.running = True
        fake_cls = mock.MagicMock()
        fake_cls.return_value.start.side_effect = OSError("no thread")
        with mock.patch("webapp.server.LegacyLabPhoneClient", fake_cls), \
                mock.patch.object(srv, "probe_legacylab", return_value=None):
            self._serve(srv, "phoneA")
        self._assert_free(srv.slots[0])
        fake_cls.return_value.stop.assert_called_once_with(wait=False)

    def test_welcome_enqueue_error_releases_the_slot(self):
        from unittest import mock

        srv = PhoneWebAppServer(port=0)
        srv.running = True
        srv._ensure_legacylab_client = lambda slot: mock.MagicMock(get_snapshot=lambda: {})
        with mock.patch("webapp.server.PhoneWebAppSlot.enqueue_json", side_effect=RuntimeError("boom")):
            self._serve(srv, "phoneB")
        self._assert_free(srv.slots[0])


if __name__ == "__main__":
    unittest.main()
