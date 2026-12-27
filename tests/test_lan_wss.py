"""
Characterization tests for the three LAN HTTPS/WSS servers and the Legacy Lab WS client.

They pin what `sensor/phone_camera.py` (PhoneCameraServer), `sensor/phone_controller.py`
(PhoneControllerServer), `webapp/server.py` (PhoneWebAppServer) and `webapp/legacylab_bridge.py`
(LegacyLabPhoneClient) do on the wire today, so the shared `sensor/lan_wss.py` stack can replace their
copies without anyone noticing. Every server is driven over `socket.socketpair()` by calling its
connection or session method directly: no fixed port is bound and no real camera is opened.

Heartbeat timing tests (5-25 s each) only run with LEGACYPSCAM_SLOW_TESTS=1.
"""
from __future__ import annotations

import json
import os
import socket
import ssl
import struct
import threading
import time
import unittest
from typing import Any, Callable, List, Optional, Tuple
from unittest import mock

import numpy as np

RFC_KEY = "dGhlIHNhbXBsZSBub25jZQ=="
RFC_ACCEPT = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
MASK = b"\x12\x34\x56\x78"
KINDS = ("cam", "ctrl", "web")
LAN_PEER = "192.168.1.99"


# ----------------------------------------------------------------------------- frame helpers
def mframe(opcode: int, payload: bytes = b"", *, fin: bool = True, masked: bool = True,
           mask: bytes = MASK, length: Optional[int] = None) -> bytes:
    """Client frame (masked by default). `length` overrides the announced length (header-only frames)."""
    n = len(payload) if length is None else int(length)
    hdr = bytearray([(0x80 if fin else 0x00) | (opcode & 0x0F)])
    mbit = 0x80 if masked else 0x00
    if n < 126:
        hdr.append(mbit | n)
    elif n < 65536:
        hdr.append(mbit | 126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(mbit | 127)
        hdr.extend(struct.pack("!Q", n))
    if masked:
        hdr.extend(mask)
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(hdr) + payload


def parse_frames(data: bytes) -> Tuple[List[Tuple[bool, int, bytes]], bytes]:
    """Splits unmasked server frames; returns (frames, unparsed tail)."""
    out: List[Tuple[bool, int, bytes]] = []
    buf = bytes(data)
    while len(buf) >= 2:
        fin, op, ln, pos = bool(buf[0] & 0x80), buf[0] & 0x0F, buf[1] & 0x7F, 2
        if ln == 126:
            if len(buf) < 4:
                break
            ln, pos = struct.unpack("!H", buf[2:4])[0], 4
        elif ln == 127:
            if len(buf) < 10:
                break
            ln, pos = struct.unpack("!Q", buf[2:10])[0], 10
        if buf[1] & 0x80:
            pos += 4
        if len(buf) < pos + ln:
            break
        out.append((fin, op, buf[pos:pos + ln]))
        buf = buf[pos + ln:]
    return out, buf


def read_all(sock: socket.socket, timeout: float = 4.0) -> bytes:
    """Reads until EOF, reset or timeout (a reset counts as the peer closing)."""
    sock.settimeout(timeout)
    data = bytearray()
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data.extend(chunk)
    except (OSError, ValueError):
        pass
    return bytes(data)


def status_line(resp: bytes) -> str:
    return resp.split(b"\r\n", 1)[0].decode("latin-1")


def ws_upgrade(path: str, *, key: str = RFC_KEY, upgrade: bool = True) -> bytes:
    lines = [f"GET {path} HTTP/1.1", "Host: x"]
    if upgrade:
        lines += ["Upgrade: websocket", "Connection: Upgrade"]
    if key:
        lines.append(f"Sec-WebSocket-Key: {key}")
    lines.append("Sec-WebSocket-Version: 13")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


def http_get(path: str) -> bytes:
    return f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode("latin-1")


# ----------------------------------------------------------------------------- server helpers
def make_server(kind: str):
    if kind == "cam":
        from sensor.phone_camera import PhoneCameraServer
        return PhoneCameraServer(port=0)
    if kind == "ctrl":
        from sensor.phone_controller import PhoneControllerServer
        return PhoneControllerServer(port=0)
    from webapp.server import PhoneWebAppServer
    srv = PhoneWebAppServer(port=0)
    # Never start a real Legacy Lab client: slot.ll_client stays None (slow poll path)
    srv._ensure_legacylab_client = lambda slot: mock.MagicMock(get_snapshot=lambda: {})
    return srv


def handle(srv, kind: str, data: bytes, *, peer: str = "127.0.0.1", shut_wr: bool = True,
           timeout: float = 4.0, client_wrap: Optional[Callable[[socket.socket], socket.socket]] = None) -> bytes:
    """Feeds one raw connection to `srv._handle_connection` and returns every byte it answered."""
    c1, c2 = socket.socketpair()
    c1.settimeout(timeout)
    addr: Any = peer if kind == "web" else (peer, 50000)
    sem_before = srv._conn_sem._value
    if kind == "cam":
        srv._conn_sem.acquire()  # the camera releases the accept-loop permit in its own finally

    def _run() -> None:
        try:
            srv._handle_connection(c2, addr)
        except Exception:
            pass
        finally:
            try:
                c2.close()
            except Exception:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    cli: socket.socket = c1
    try:
        if client_wrap is not None:
            cli = client_wrap(c1)
        if data:
            cli.sendall(data)
        if shut_wr and client_wrap is None:
            c1.shutdown(socket.SHUT_WR)
        resp = read_all(cli, timeout)
    finally:
        try:
            cli.close()
        except Exception:
            pass
        c1.close()
    th.join(timeout)
    assert srv._conn_sem._value == sem_before, "a direct _handle_connection call must not leak or add permits"
    return resp


class WsSession:
    """Runs one server WebSocket session over a socketpair with srv.running=True."""

    def __init__(self, kind: str, srv, *, initial: bytes = b"", cid: str = "a") -> None:
        self.kind, self.srv = kind, srv
        self.c1, self.c2 = socket.socketpair()
        self.c1.settimeout(3.0)
        self.buf = bytearray()
        self.frames: List[Tuple[bool, int, bytes]] = []
        self.eof = False
        srv.running = True

        def _run() -> None:
            try:
                if kind == "cam":
                    srv._run_websocket_session(self.c2, "127.0.0.1", initial_buf=initial)
                elif kind == "ctrl":
                    srv._serve_websocket(self.c2, "127.0.0.1", client_id=cid, initial_buf=initial)
                else:
                    srv._serve_websocket(self.c2, "127.0.0.1", cid, initial)
            finally:
                try:
                    self.c2.close()
                except Exception:
                    pass

        self.thread = threading.Thread(target=_run, daemon=True)
        self.thread.start()

    def send(self, data: bytes) -> None:
        self.c1.sendall(data)

    def _pump(self, timeout: float) -> None:
        self.c1.settimeout(timeout)
        try:
            chunk = self.c1.recv(65536)
            if not chunk:
                self.eof = True
            self.buf.extend(chunk)
        except socket.timeout:
            pass
        except (OSError, ValueError):
            self.eof = True
        new, tail = parse_frames(bytes(self.buf))
        self.frames.extend(new)
        self.buf = bytearray(tail)

    def wait_for(self, pred: Callable[[List[Tuple[bool, int, bytes]]], bool], timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred(self.frames):
                return True
            if self.eof:
                return pred(self.frames)
            self._pump(0.05)
        return pred(self.frames)

    def wait_closed(self, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while not self.eof and time.monotonic() < deadline:
            self._pump(0.05)
        self.thread.join(max(0.0, deadline - time.monotonic()) + 0.5)
        return self.eof

    def ops(self) -> List[int]:
        return [op for _, op, _ in self.frames]

    def close(self) -> None:
        try:
            if not self.eof:
                self.c1.sendall(mframe(0x08, struct.pack("!H", 1000)))
        except Exception:
            pass
        self.wait_closed(3.0)
        self.c1.close()
        self.srv.running = False


def welcome_seen(kind: str) -> Callable[[List[Tuple[bool, int, bytes]]], bool]:
    """The first text frame every server pushes when a session starts (config / welcome)."""
    return lambda frames: any(op == 0x01 for _, op, _ in frames)


def patch_delivery(kind: str, srv) -> Tuple[List[Any], List[Any]]:
    """Captures text and binary deliveries without running the real handlers."""
    texts: List[Any] = []
    bins: List[Any] = []
    if kind == "cam":
        srv._handle_json_message = lambda raw, sock=None: texts.append(raw)
        srv._handle_binary_frame = lambda payload: bins.append(payload)
    elif kind == "ctrl":
        srv._process_client_message = lambda msg, slot_idx=0: texts.append(msg)
    else:
        srv._process_phone_message = lambda slot, msg: texts.append(msg)
    return texts, bins


def poll(pred: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# ============================================================================= frame encoding
class TestWsFrameEncodingParity(unittest.TestCase):
    LENGTHS = (0, 1, 125, 126, 65535, 65536, 70000)
    OPCODES = (0x01, 0x02, 0x08, 0x09, 0x0A)

    def test_server_encoders_byte_identical(self):
        from sensor.phone_camera import PhoneCameraServer
        from sensor.phone_controller import PhoneControllerServer
        from webapp.server import _ws_encode_server_frame

        for n in self.LENGTHS:
            payload = bytes((i * 7) & 0xFF for i in range(n))
            for op in self.OPCODES:
                cam = PhoneCameraServer._build_ws_frame(op, payload)
                ctrl = PhoneControllerServer._build_ws_frame(op, payload)
                web = _ws_encode_server_frame(op, payload)
                self.assertEqual(cam, ctrl)
                self.assertEqual(cam, web)
                self.assertTrue(cam.endswith(payload))
        self.assertEqual(PhoneCameraServer._build_ws_frame(1, b"x" * 125)[:2], b"\x81\x7d")
        self.assertEqual(PhoneCameraServer._build_ws_frame(1, b"x" * 65535)[:4], b"\x81\x7e\xff\xff")
        self.assertEqual(PhoneCameraServer._build_ws_frame(1, b"x" * 65536)[:10], b"\x81\x7f" + struct.pack("!Q", 65536))
        self.assertEqual(PhoneCameraServer._build_ws_frame(0x18, b""), b"\x88\x00")

    def test_client_encoder_golden_with_fixed_mask(self):
        import webapp.legacylab_bridge as ll

        key = b"\x01\x02\x03\x04"
        with mock.patch.object(ll.os, "urandom", return_value=key):
            for n in (0, 125, 126, 65536):
                payload = bytes((i * 13) & 0xFF for i in range(n))
                fr = ll._ws_encode_client_frame(0x01, payload)
                if n < 126:
                    hdr = bytes([0x81, 0x80 | n])
                elif n < 65536:
                    hdr = bytes([0x81, 0xFE]) + struct.pack("!H", n)
                else:
                    hdr = bytes([0x81, 0xFF]) + struct.pack("!Q", n)
                masked = bytes(b ^ key[i & 3] for i, b in enumerate(payload))
                self.assertEqual(fr, hdr + key + masked)

    def test_accept_key_rfc_sample_all_servers(self):
        for kind in KINDS:
            srv = make_server(kind)
            resp = handle(srv, kind, ws_upgrade(f"/ws?t={srv.session_token}&cid=k"))
            self.assertIn(f"Sec-WebSocket-Accept: {RFC_ACCEPT}\r\n".encode(), resp, kind)
            self.assertTrue(
                resp.startswith(
                    b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                    + f"Sec-WebSocket-Accept: {RFC_ACCEPT}\r\n\r\n".encode()
                ),
                kind,
            )


# ============================================================================= HTTP front
class TestHttpFrontCharacterization(unittest.TestCase):
    def test_oversized_header(self):
        # 16384 bytes without the terminator: the reader stops right at its cap
        prefix = b"GET /?t=x HTTP/1.1\r\nX-Pad: "
        blob = prefix + b"a" * (16384 - len(prefix))
        self.assertEqual(len(blob), 16384)
        out = {k: handle(make_server(k), k, blob, shut_wr=False) for k in KINDS}
        self.assertEqual(status_line(out["cam"]), "HTTP/1.1 431 Request Header Fields Too Large")
        self.assertEqual(status_line(out["ctrl"]), "HTTP/1.1 431 Request Header Fields Too Large")
        self.assertEqual(out["cam"], b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        self.assertEqual(out["web"], b"")

    def test_partial_header_then_eof(self):
        out = {k: handle(make_server(k), k, b"GET / HTTP/1.1\r\nHost: x\r\n") for k in KINDS}
        self.assertEqual(status_line(out["cam"]), "HTTP/1.1 431 Request Header Fields Too Large")
        self.assertEqual(out["ctrl"], b"")
        self.assertEqual(out["web"], b"")

    def test_empty_connection_gets_nothing(self):
        for k in KINDS:
            self.assertEqual(handle(make_server(k), k, b""), b"", k)

    def test_bare_request_line(self):
        out = {k: handle(make_server(k), k, b"GET\r\n\r\n") for k in KINDS}
        self.assertEqual(status_line(out["cam"]), "HTTP/1.1 403 Forbidden")
        self.assertIn(b"Content-Type: text/html; charset=utf-8", out["cam"])
        self.assertEqual(out["ctrl"], b"")
        self.assertEqual(out["web"], b"")

    def _status(self, kind: str, ctx: Any, peer: str, req: str) -> str:
        srv = make_server(kind)
        srv._ssl_ctx = ctx
        srv.actual_port = 8000
        tok = srv.session_token
        data = http_get(f"/?t={tok}") if req == "get" else ws_upgrade(f"/ws?t={tok}&cid=m")
        return status_line(handle(srv, kind, data, peer=peer))

    def test_cleartext_policy_matrix(self):
        ok = "HTTP/1.1 200 OK"
        sw = "HTTP/1.1 101 Switching Protocols"
        rd = "HTTP/1.1 302 Found"
        up = "HTTP/1.1 426 Upgrade Required"
        tls = mock.MagicMock()
        expected = {
            # (kind, ctx, peer, request): status line
            ("cam", None, "127.0.0.1", "get"): ok, ("cam", None, LAN_PEER, "get"): ok,
            ("cam", tls, "127.0.0.1", "get"): ok, ("cam", tls, LAN_PEER, "get"): rd,
            ("cam", None, "127.0.0.1", "ws"): sw, ("cam", None, LAN_PEER, "ws"): sw,
            ("cam", tls, "127.0.0.1", "ws"): sw, ("cam", tls, LAN_PEER, "ws"): rd,
            ("ctrl", None, "127.0.0.1", "get"): ok, ("ctrl", None, LAN_PEER, "get"): up,
            ("ctrl", tls, "127.0.0.1", "get"): ok, ("ctrl", tls, LAN_PEER, "get"): rd,
            ("ctrl", None, "127.0.0.1", "ws"): sw, ("ctrl", None, LAN_PEER, "ws"): up,
            ("ctrl", tls, "127.0.0.1", "ws"): sw, ("ctrl", tls, LAN_PEER, "ws"): rd,
            ("web", None, "127.0.0.1", "get"): ok, ("web", None, LAN_PEER, "get"): ok,
            ("web", tls, "127.0.0.1", "get"): rd, ("web", tls, LAN_PEER, "get"): rd,
            ("web", None, "127.0.0.1", "ws"): sw, ("web", None, LAN_PEER, "ws"): sw,
            ("web", tls, "127.0.0.1", "ws"): up, ("web", tls, LAN_PEER, "ws"): up,
        }
        for (kind, ctx, peer, req), want in expected.items():
            with self.subTest(kind=kind, tls=ctx is not None, peer=peer, req=req):
                self.assertEqual(self._status(kind, ctx, peer, req), want)

    def test_426_and_302_reply_bytes(self):
        srv = make_server("ctrl")
        resp = handle(srv, "ctrl", http_get(f"/?t={srv.session_token}"), peer=LAN_PEER)
        self.assertEqual(resp, b"HTTP/1.1 426 Upgrade Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        for kind in KINDS:
            srv = make_server(kind)
            srv._ssl_ctx = mock.MagicMock()
            srv.actual_port = 8123
            resp = handle(srv, kind, http_get("/a/b?t=zz"), peer=LAN_PEER)
            self.assertEqual(
                resp,
                (
                    "HTTP/1.1 302 Found\r\n"
                    f"Location: https://{srv.get_active_ip()}:8123/a/b?t=zz\r\n"
                    "Cache-Control: no-store\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                ).encode("ascii"),
                kind,
            )
        srv = make_server("web")
        srv._ssl_ctx = mock.MagicMock()
        resp = handle(srv, "web", ws_upgrade("/ws?t=zz"), peer=LAN_PEER)
        self.assertEqual(status_line(resp), "HTTP/1.1 426 Upgrade Required")
        self.assertTrue(resp.endswith(b"\r\n\r\nTLS Required (use wss://)"))

    def test_ws_route_matching(self):
        out = {}
        for k in KINDS:
            srv = make_server(k)
            out[k] = status_line(handle(srv, k, ws_upgrade(f"/wsx?t={srv.session_token}", upgrade=False)))
        self.assertEqual(out["cam"], "HTTP/1.1 101 Switching Protocols")
        self.assertEqual(out["ctrl"], "HTTP/1.1 404 Not Found")
        self.assertEqual(out["web"], "HTTP/1.1 200 OK")

    def test_missing_ws_key(self):
        out = {}
        for k in KINDS:
            srv = make_server(k)
            out[k] = handle(srv, k, ws_upgrade(f"/ws?t={srv.session_token}", key=""))
        self.assertEqual(out["cam"], b"")
        self.assertEqual(out["ctrl"], b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
        self.assertEqual(status_line(out["web"]), "HTTP/1.1 400 Bad Request")
        self.assertTrue(out["web"].endswith(b"Missing Sec-WebSocket-Key"))

    def test_bad_token_ws_reply_shapes(self):
        out = {k: handle(make_server(k), k, ws_upgrade("/ws?t=nope")) for k in KINDS}
        self.assertEqual(
            out["cam"],
            b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\n"
            b"Connection: close\r\n\r\nInvalid or expired pairing token",
        )
        self.assertEqual(out["ctrl"], b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
        head, _, rest = out["web"].partition(b"\r\n\r\n")
        self.assertEqual(
            head + b"\r\n\r\n",
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            + f"Sec-WebSocket-Accept: {RFC_ACCEPT}\r\n\r\n".encode(),
        )
        self.assertEqual(rest, b"\x88\x11" + struct.pack("!H", 4403) + b"Session expired")

    def test_redirect_non_ascii_path(self):
        out = {}
        for k in KINDS:
            srv = make_server(k)
            srv._ssl_ctx = mock.MagicMock()
            out[k] = handle(srv, k, b"GET /\xe9?t=x HTTP/1.1\r\nHost: x\r\n\r\n", peer=LAN_PEER)
        self.assertEqual(status_line(out["cam"]), "HTTP/1.1 302 Found")
        self.assertIn(b":0/?t=x\r\n", out["cam"])
        self.assertEqual(status_line(out["web"]), "HTTP/1.1 302 Found")
        # Pinned (DIFF P): the controller's strict ascii encode raises, so nothing is sent
        self.assertEqual(out["ctrl"], b"")

    def test_non_ascii_token(self):
        # Pinned (DIFF G): str compare_digest raises TypeError for a non-ASCII ?t= value in camera and
        # controller, so the connection drops with no reply and the limiter never counts it.
        out, logs = {}, {}
        for k in KINDS:
            srv = make_server(k)
            out[k] = handle(srv, k, http_get("/?t=%C3%A9"))
            logs[k] = dict(srv._auth_fail_log)
        self.assertEqual(out["cam"], b"")
        self.assertEqual(logs["cam"], {})
        self.assertEqual(out["ctrl"], b"")
        self.assertEqual(logs["ctrl"], {})
        self.assertEqual(status_line(out["web"]), "HTTP/1.1 403 Forbidden")
        self.assertEqual(len(logs["web"]["127.0.0.1"]), 1)

    def test_valid_get_and_404_shapes(self):
        srv = make_server("ctrl")
        resp = handle(srv, "ctrl", http_get(f"/nope?t={srv.session_token}"))
        self.assertEqual(resp, b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        srv = make_server("cam")
        resp = handle(srv, "cam", http_get(f"/?t={srv.session_token}"))
        head = resp.split(b"\r\n\r\n", 1)[0].decode("ascii").split("\r\n")
        self.assertEqual(head[0], "HTTP/1.1 200 OK")
        self.assertEqual(
            [h.split(":", 1)[0] for h in head[1:]],
            ["Content-Type", "Content-Length", "Cache-Control", "Pragma", "Expires", "Referrer-Policy",
             "X-Content-Type-Options", "X-Frame-Options", "Connection"],
        )
        srv = make_server("web")
        resp = handle(srv, "web", http_get("/favicon.ico"))
        self.assertEqual(
            resp,
            b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 9\r\nCache-Control: no-store\r\n"
            b"X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\n"
            b"Connection: close\r\n\r\nNot Found",
        )

    def test_tls_sniff_serves_https_on_the_same_port(self):
        from sensor.tls_manager import SelfSignedTLSManager

        services = {"cam": "phone_cam", "ctrl": "phone_ctrl", "web": "phone_webapp"}
        cctx = ssl.create_default_context()
        cctx.check_hostname = False
        cctx.verify_mode = ssl.CERT_NONE
        for kind in KINDS:
            srv = make_server(kind)
            srv._ssl_ctx = SelfSignedTLSManager.create_ssl_context("127.0.0.1", service_name=services[kind])
            resp = handle(
                srv, kind, http_get(f"/?t={srv.session_token}"), peer=LAN_PEER,
                client_wrap=lambda s: cctx.wrap_socket(s, server_hostname="127.0.0.1"),
            )
            self.assertEqual(status_line(resp), "HTTP/1.1 200 OK", kind)


# ============================================================================= auth limiter
class TestAuthRateLimitCharacterization(unittest.TestCase):
    def _bad(self, srv, kind: str, peer: str = "127.0.0.1") -> bytes:
        return handle(srv, kind, http_get("/?t=wrong"), peer=peer)

    def test_camera_and_ctrl_16th_failure_gets_429_with_retry_after(self):
        for kind in ("cam", "ctrl"):
            srv = make_server(kind)
            codes = [status_line(self._bad(srv, kind)) for _ in range(17)]
            self.assertEqual(codes[:15], ["HTTP/1.1 403 Forbidden"] * 15, kind)
            self.assertEqual(codes[15:], ["HTTP/1.1 429 Too Many Requests"] * 2, kind)
            self.assertEqual(
                self._bad(srv, kind),
                b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 30\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )

    def test_blocked_attempts_extend_log(self):
        for kind in ("cam", "ctrl"):
            srv = make_server(kind)
            for _ in range(17):
                self._bad(srv, kind)
            self.assertEqual(len(srv._auth_fail_log["127.0.0.1"]), 17, kind)

    def test_webapp_11th_gets_429_and_blocked_not_recorded(self):
        srv = make_server("web")
        codes = [status_line(self._bad(srv, "web")) for _ in range(12)]
        self.assertEqual(codes[:10], ["HTTP/1.1 403 Forbidden"] * 10)
        self.assertEqual(codes[10:], ["HTTP/1.1 429 Too Many Requests"] * 2)
        self.assertEqual(len(srv._auth_fail_log["127.0.0.1"]), 10)
        resp = self._bad(srv, "web")
        self.assertTrue(resp.endswith(b"\r\n\r\nToo many authentication failures"))
        self.assertNotIn(b"Retry-After", resp)

    def test_webapp_favicon_not_counted(self):
        srv = make_server("web")
        for _ in range(3):
            self.assertEqual(status_line(handle(srv, "web", http_get("/favicon.ico"))), "HTTP/1.1 404 Not Found")
        self.assertEqual(dict(srv._auth_fail_log), {})

    def test_camera_counts_cleartext_lan_failure_before_redirect_ctrl_does_not(self):
        counts = {}
        for kind in KINDS:
            srv = make_server(kind)
            srv._ssl_ctx = mock.MagicMock()
            self.assertEqual(status_line(self._bad(srv, kind, peer=LAN_PEER)), "HTTP/1.1 302 Found")
            counts[kind] = len(srv._auth_fail_log.get(LAN_PEER, []))
        self.assertEqual(counts, {"cam": 1, "ctrl": 0, "web": 0})

    def test_valid_token_bypasses_lockout_all_servers(self):
        for kind in KINDS:
            srv = make_server(kind)
            srv._auth_fail_log["127.0.0.1"] = [time.monotonic()] * 20
            self.assertEqual(status_line(self._bad(srv, kind)), "HTTP/1.1 429 Too Many Requests", kind)
            resp = handle(srv, kind, http_get(f"/?t={srv.session_token}"))
            self.assertEqual(status_line(resp), "HTTP/1.1 200 OK", kind)

    def test_window_expiry(self):
        for kind, age in (("cam", 31.0), ("ctrl", 31.0), ("web", 61.0)):
            srv = make_server(kind)
            srv._auth_fail_log["127.0.0.1"] = [time.monotonic() - age] * 20
            self.assertEqual(status_line(self._bad(srv, kind)), "HTTP/1.1 403 Forbidden", kind)

    def test_over_256_ips(self):
        for kind in ("cam", "ctrl"):
            srv = make_server(kind)
            now = time.monotonic()
            srv._auth_fail_log = {f"10.0.{i // 256}.{i % 256}": [now] for i in range(300)}
            self._bad(srv, kind)
            self.assertEqual(len(srv._auth_fail_log), 301, kind)  # fresh entries are never evicted
            # Expired entries are pruned (the log dict is replaced) once it holds more than 256 IPs
            srv._auth_fail_log = {f"10.1.{i // 256}.{i % 256}": [now - 40.0] for i in range(300)}
            before = srv._auth_fail_log
            self._bad(srv, kind)
            self.assertEqual(list(srv._auth_fail_log), ["127.0.0.1"], kind)
            self.assertIsNot(srv._auth_fail_log, before, kind)
        srv = make_server("web")
        for i in range(300):
            srv._record_auth_failure(f"10.0.{i // 256}.{i % 256}")
        self.assertLessEqual(len(srv._auth_fail_log), 257)
        self.assertIn("10.0.1.43", srv._auth_fail_log)  # the newest survive, the oldest are evicted
        self.assertNotIn("10.0.0.0", srv._auth_fail_log)


# ============================================================================= WS sessions
class TestWsSessionCharacterization(unittest.TestCase):
    def _session(self, kind: str, **kw) -> Tuple[Any, WsSession, List[Any], List[Any]]:
        srv = make_server(kind)
        texts, bins = patch_delivery(kind, srv)
        sess = WsSession(kind, srv, **kw)
        self.addCleanup(sess.close)
        return srv, sess, texts, bins

    def test_pipelined_frame_in_leftover_delivered(self):
        for kind in KINDS:
            _, sess, texts, _ = self._session(kind, initial=mframe(0x01, b'{"t":"pipelined"}'))
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            got = texts[0] if kind != "cam" else json.loads(texts[0])
            self.assertEqual(got, {"t": "pipelined"}, kind)

    def test_text_payload_types(self):
        for kind in KINDS:
            _, sess, texts, _ = self._session(kind)
            sess.send(mframe(0x01, '{"t":"\u00e9"}'.encode("utf-8")))
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            if kind == "cam":
                self.assertIsInstance(texts[0], str)
                self.assertEqual(texts[0], '{"t":"\u00e9"}')
            else:
                self.assertEqual(texts[0], {"t": "\u00e9"}, kind)

    def test_fragmented_text_with_interleaved_ping(self):
        for kind in KINDS:
            _, sess, texts, _ = self._session(kind)
            sess.send(
                mframe(0x01, b'{"a":', fin=False) + mframe(0x09, b"xy") + mframe(0x00, b"1}", fin=True)
            )
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            got = texts[0] if kind != "cam" else json.loads(texts[0])
            self.assertEqual(got, {"a": 1}, kind)
            self.assertTrue(sess.wait_for(lambda fr: any(op == 0x0A for _, op, _ in fr)), kind)
            self.assertEqual([p for _, op, p in sess.frames if op == 0x0A], [b"xy"], kind)

    def test_ping_200_byte_payload_pong_length(self):
        want = {"cam": 125, "ctrl": 200, "web": 125}
        for kind in KINDS:
            _, sess, _, _ = self._session(kind)
            payload = bytes(range(200))
            sess.send(mframe(0x09, payload))
            self.assertTrue(sess.wait_for(lambda fr: any(op == 0x0A for _, op, _ in fr)), kind)
            pong = [p for _, op, p in sess.frames if op == 0x0A][0]
            self.assertEqual(pong, payload[: want[kind]], kind)

    def test_unmasked_frame_closes(self):
        for kind in KINDS:
            _, sess, texts, _ = self._session(kind)
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            sess.send(mframe(0x01, b'{"t":"x"}', masked=False))
            self.assertTrue(sess.wait_closed(), kind)
            self.assertEqual(texts, [], kind)

    def test_oversize_length_closes(self):
        limits = {"cam": 4 * 1024 * 1024, "ctrl": 65536, "web": 262144}
        for kind in KINDS:
            _, sess, _, _ = self._session(kind)
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            hdr = mframe(0x02, b"", length=limits[kind] + 1)[:10]  # 2 + 8 length bytes, no mask key
            sess.send(hdr)
            self.assertTrue(sess.wait_closed(2.0), kind)

    def test_frame_at_limit_is_read(self):
        # The per-frame cap is inclusive: a text frame of exactly the cap is accepted (controller)
        _, sess, texts, _ = self._session("ctrl")
        body = b'{"t":"' + b"a" * (65536 - 9) + b'"}'
        self.assertEqual(len(body), 65535)
        sess.send(mframe(0x01, body + b" "))
        self.assertTrue(poll(lambda t=texts: len(t) == 1, 3.0))

    def test_orphan_continuation(self):
        for kind in KINDS:
            _, sess, texts, _ = self._session(kind)
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            sess.send(mframe(0x00, b"zz") + mframe(0x01, b'{"t":"after"}'))
            if kind == "ctrl":
                self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
                self.assertFalse(sess.wait_closed(0.3), kind)
            else:
                self.assertTrue(sess.wait_closed(), kind)
                self.assertEqual(texts, [], kind)

    def test_fragmented_binary(self):
        for kind in KINDS:
            _, sess, texts, bins = self._session(kind)
            sess.send(mframe(0x02, b"ab", fin=False) + mframe(0x00, b"cd") + mframe(0x01, b'{"t":"t"}'))
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            if kind == "cam":
                self.assertEqual(len(bins), 1)
                self.assertIs(type(bins[0]), bytes)
                self.assertEqual(bins[0], b"abcd")
            else:
                self.assertEqual(bins, [], kind)

    def test_binary_inside_text_fragment(self):
        # Controller: binary frames never disturb a text message in progress
        _, sess, texts, _ = self._session("ctrl")
        sess.send(mframe(0x01, b'{"a":', fin=False) + mframe(0x02, b"bin") + mframe(0x00, b"2}"))
        self.assertTrue(poll(lambda t=texts: len(t) == 1))
        self.assertEqual(texts[0], {"a": 2})
        # Camera and webapp: a new data frame restarts reassembly, so the continuation is complete garbage
        for kind in ("cam", "web"):
            _, sess, texts, bins = self._session(kind)
            sess.send(mframe(0x01, b'{"a":', fin=False) + mframe(0x01, b'{"b":3}') + mframe(0x00, b"x"))
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            got = texts[0] if kind != "cam" else json.loads(texts[0])
            self.assertEqual(got, {"b": 3}, kind)
            self.assertTrue(sess.wait_closed(), kind)

    def test_unfragmented_binary_is_ndarray_for_camera(self):
        _, sess, texts, bins = self._session("cam")
        payload = bytes((i * 31) & 0xFF for i in range(70000))
        sess.send(mframe(0x02, payload))
        self.assertTrue(poll(lambda: len(bins) == 1))
        self.assertIsInstance(bins[0], np.ndarray)
        self.assertEqual(bins[0].dtype, np.uint8)
        self.assertEqual(bins[0].tobytes(), payload)
        sess.send(mframe(0x02, b""))
        self.assertTrue(poll(lambda: len(bins) == 2))
        self.assertEqual(bins[1], b"")
        for kind in ("ctrl", "web"):
            _, sess, texts, bins = self._session(kind)
            sess.send(mframe(0x02, b"\xff\xd8") + mframe(0x01, b'{"t":"t"}'))
            self.assertTrue(poll(lambda t=texts: len(t) == 1), kind)
            self.assertEqual(bins, [])

    def test_client_close_not_echoed(self):
        for kind in KINDS:
            _, sess, _, _ = self._session(kind)
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            sess.send(mframe(0x08, struct.pack("!H", 1000)))
            self.assertTrue(sess.wait_closed(), kind)
            self.assertNotIn(0x08, sess.ops(), kind)

    def test_server_close_bytes_camera(self):
        srv, sess, _, _ = self._session("cam")
        self.assertTrue(sess.wait_for(welcome_seen("cam")))
        self.assertTrue(poll(lambda: srv._client_sock is not None))
        srv.disconnect_client(rotate_token=False)
        self.assertTrue(sess.wait_closed())
        self.assertEqual(sess.frames[-2:], [(True, 0x01, b'{"type": "disconnect"}'), (True, 0x08, b"\x0f\xa1")])

    def test_server_close_bytes_controller(self):
        srv, sess, _, _ = self._session("ctrl")
        self.assertTrue(sess.wait_for(welcome_seen("ctrl")))
        self.assertTrue(srv.remove_slot(0))
        self.assertTrue(sess.wait_closed())
        self.assertEqual(sess.frames[-1], (True, 0x08, struct.pack("!H", 4401) + b"Removed from player slot"))

    def test_server_close_bytes_webapp(self):
        srv, sess, _, _ = self._session("web")
        self.assertTrue(sess.wait_for(welcome_seen("web")))
        self.assertTrue(srv.disconnect_slot(0))
        self.assertTrue(sess.wait_closed())
        self.assertEqual(
            sess.frames[-2:],
            [(True, 0x01, b'{"t":"kicked"}'), (True, 0x08, struct.pack("!H", 4401) + b"Removed from player slot")],
        )
        srv, sess, _, _ = self._session("web")
        self.assertTrue(sess.wait_for(welcome_seen("web")))
        srv.disconnect_all(rotate_token=False)
        self.assertTrue(sess.wait_closed())
        self.assertEqual(sess.frames[-1], (True, 0x08, struct.pack("!H", 4401) + b"Disconnected"))

    def test_slots_full_4409(self):
        for kind, reason in (("ctrl", b"All 4 player slots are full"), ("web", b"All 6 slots full")):
            srv = make_server(kind)
            for i, s in enumerate(srv.slots):
                s.reserved = True
                s.client_id = f"other{i}"
            sess = WsSession(kind, srv, cid="newcomer")
            self.assertTrue(sess.wait_closed(), kind)
            self.assertEqual(sess.frames, [(True, 0x08, struct.pack("!H", 4409) + reason)], kind)
            sess.close()

    def test_welcome_frames(self):
        srv, sess, _, _ = self._session("cam")
        self.assertTrue(sess.wait_for(welcome_seen("cam")))
        cfg = json.loads(sess.frames[0][2])
        self.assertEqual(cfg["type"], "config")
        srv, sess, _, _ = self._session("ctrl", cid="w")
        self.assertTrue(sess.wait_for(welcome_seen("ctrl")))
        self.assertEqual(json.loads(sess.frames[0][2])["cmd"], "welcome")
        self.assertEqual(srv.slots[0].client_id, "w")
        srv, sess, _, _ = self._session("web", cid="w")
        self.assertTrue(sess.wait_for(welcome_seen("web")))
        self.assertEqual(json.loads(sess.frames[0][2])["t"], "welcome")

    def test_session_end_resets_slot_but_keeps_reservation(self):
        for kind in ("ctrl", "web"):
            srv, sess, _, _ = self._session(kind, cid="keep")
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            sess.close()
            slot = srv.slots[0]
            self.assertTrue(poll(lambda s=slot: s.client_sock is None), kind)
            self.assertFalse(slot.is_client_connected, kind)
            self.assertTrue(slot.reserved, kind)
            self.assertEqual(slot.client_id, "keep", kind)
        srv, sess, _, _ = self._session("cam")
        self.assertTrue(sess.wait_for(welcome_seen("cam")))
        sess.close()
        self.assertIsNone(srv._client_sock)
        self.assertFalse(srv.is_client_connected)


# ============================================================================= heartbeat timing
@unittest.skipUnless(os.environ.get("LEGACYPSCAM_SLOW_TESTS") == "1", "set LEGACYPSCAM_SLOW_TESTS=1 (about 1 min)")
class TestHeartbeatTimingCharacterization(unittest.TestCase):
    def _idle(self, kind: str, ping_after: Optional[float], close_after: float) -> None:
        srv = make_server(kind)
        patch_delivery(kind, srv)
        sess = WsSession(kind, srv)
        t0 = time.monotonic()
        try:
            self.assertTrue(sess.wait_for(welcome_seen(kind)))
            if ping_after is not None:
                self.assertTrue(sess.wait_for(lambda fr: 0x09 in [op for _, op, _ in fr], ping_after + 2.0))
                self.assertGreater(time.monotonic() - t0, ping_after - 0.5)
                self.assertEqual([p for _, op, p in sess.frames if op == 0x09][0], b"hb")
            self.assertTrue(sess.wait_closed(close_after + 3.0))
            elapsed = time.monotonic() - t0
            self.assertGreater(elapsed, close_after - 1.0)
            if ping_after is None:
                self.assertNotIn(0x09, sess.ops())
        finally:
            sess.close()

    def test_camera_pings_every_5s_and_drops_after_20s(self):
        self._idle("cam", 5.0, 20.0)

    def test_controller_pings_every_8s_and_drops_after_24s(self):
        self._idle("ctrl", 8.0, 24.0)

    def test_webapp_never_pings_and_drops_after_8s(self):
        self._idle("web", None, 8.0)


# ============================================================================= Legacy Lab client
class _ScriptedLegacyLab:
    """One-shot Legacy Lab WS mock: answers the upgrade, then writes `script` bytes once per connection."""

    def __init__(self, script: bytes = b"", status: bytes = b"HTTP/1.1 101 Switching Protocols") -> None:
        self.script, self.status = script, status
        self.client_frames: List[Tuple[int, bool, bytes]] = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.sock.settimeout(0.3)
        self.port = self.sock.getsockname()[1]
        self.running = True
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while self.running:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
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
            conn.sendall(self.status + b"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n" + self.script)
            buf = b""
            while self.running:
                try:
                    c = conn.recv(65536)
                except socket.timeout:
                    continue
                if not c:
                    return
                buf += c
                while len(buf) >= 2:
                    op, masked, ln, pos = buf[0] & 0x0F, bool(buf[1] & 0x80), buf[1] & 0x7F, 2
                    if ln == 126:
                        ln, pos = struct.unpack("!H", buf[2:4])[0], 4
                    elif ln == 127:
                        ln, pos = struct.unpack("!Q", buf[2:10])[0], 10
                    key = buf[pos:pos + 4] if masked else b""
                    pos += 4 if masked else 0
                    if len(buf) < pos + ln:
                        break
                    p = buf[pos:pos + ln]
                    if masked:
                        p = bytes(b ^ key[i & 3] for i, b in enumerate(p))
                    self.client_frames.append((op, masked, p))
                    buf = buf[pos + ln:]
        except Exception:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self.running = False
        self.sock.close()


def _server_frame(op: int, payload: bytes, *, fin: bool = True, mask: Optional[bytes] = None) -> bytes:
    if mask is not None:
        return mframe(op, payload, fin=fin, mask=mask)
    return mframe(op, payload, fin=fin, masked=False)


class TestLegacyLabClientCodecCharacterization(unittest.TestCase):
    def _client(self, srv: _ScriptedLegacyLab):
        from webapp.legacylab_bridge import LegacyLabPhoneClient

        p = mock.patch("webapp.legacylab_bridge.discover_legacylab_server", return_value=None)
        p.start()
        self.addCleanup(p.stop)
        cli = LegacyLabPhoneClient(phone_name="T", phone_uuid="u-1", host="127.0.0.1", port=srv.port)
        cli.start()
        self.addCleanup(srv.close)
        self.addCleanup(cli.stop)
        return cli

    def test_masked_server_frame_accepted_and_processed(self):
        cont = json.dumps({"__class": "JD_PhoneDataCmdHandshakeContinue", "phoneID": 3}).encode()
        srv = _ScriptedLegacyLab(_server_frame(0x01, cont, mask=b"\x09\x08\x07\x06"))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.handshake_done, 3.0))
        self.assertEqual(cli.phone_id, 3)

    def test_fragmented_server_text_is_reassembled(self):
        cont = json.dumps({"__class": "JD_PhoneDataCmdHandshakeContinue", "phoneID": 5}).encode()
        srv = _ScriptedLegacyLab(
            _server_frame(0x01, cont[:7], fin=False) + _server_frame(0x09, b"p") + _server_frame(0x00, cont[7:])
        )
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.phone_id == 5, 3.0))

    def test_orphan_continuation_sets_last_error(self):
        srv = _ScriptedLegacyLab(_server_frame(0x00, b"zz"))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error == "Unexpected WS continuation frame", 3.0))

    def test_over_limit_fragments_set_last_error(self):
        big = b"a" * (3 * 1024 * 1024)
        srv = _ScriptedLegacyLab(_server_frame(0x01, big, fin=False) + _server_frame(0x00, big))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error == "Fragmented WS message exceeded limit", 5.0))

    def test_oversize_frame_sets_last_error(self):
        n = 4 * 1024 * 1024 + 1
        srv = _ScriptedLegacyLab(b"\x81\x7f" + struct.pack("!Q", n))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error == f"Legacy Lab WS frame exceeded limit ({n} bytes)", 3.0))

    def test_server_close_sets_last_error(self):
        srv = _ScriptedLegacyLab(_server_frame(0x08, struct.pack("!H", 1000)))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error == "Legacy Lab closed WebSocket", 3.0))

    def test_200_byte_ping_gives_masked_125_byte_pong(self):
        payload = bytes(range(200))
        srv = _ScriptedLegacyLab(_server_frame(0x09, payload))
        cli = self._client(srv)
        self.assertTrue(poll(lambda: any(op == 0x0A for op, _, _ in srv.client_frames), 3.0))
        pong = [(m, p) for op, m, p in srv.client_frames if op == 0x0A][0]
        self.assertEqual(pong, (True, payload[:125]))
        self.assertTrue(cli.connected)
        hello = [p for op, _, p in srv.client_frames if op == 0x01][0]
        self.assertEqual(json.loads(hello)["root"]["__class"], "JD_PhoneDataCmdHandshakeHello")

    def test_non_101_status_is_rejected(self):
        srv = _ScriptedLegacyLab(status=b"HTTP/1.1 403 Forbidden")
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error.startswith("Legacy Lab WS rejected"), 3.0))
        self.assertEqual(cli.last_error, "Legacy Lab WS rejected: HTTP/1.1 403 Forbidden")


if __name__ == "__main__":
    unittest.main()
