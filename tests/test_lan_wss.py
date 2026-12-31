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

import base64
import hashlib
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
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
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
    sem_before = srv._conn_sem._value  # the accept-loop wrapper owns the permit, never _handle_connection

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
        for k in KINDS:
            self.assertEqual(
                out[k], b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", k
            )

    def test_partial_header_then_eof(self):
        # The peer went away mid-head: nothing to answer (the camera used to send a misleading 431)
        out = {k: handle(make_server(k), k, b"GET / HTTP/1.1\r\nHost: x\r\n") for k in KINDS}
        self.assertEqual(out, {k: b"" for k in KINDS})

    def test_empty_connection_gets_nothing(self):
        for k in KINDS:
            self.assertEqual(handle(make_server(k), k, b""), b"", k)

    def test_bare_request_line(self):
        # A request line without a target is dropped everywhere (the camera used to serve its 403 page)
        out = {k: handle(make_server(k), k, b"GET\r\n\r\n") for k in KINDS}
        self.assertEqual(out, {k: b"" for k in KINDS})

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
            ("cam", None, "127.0.0.1", "get"): ok, ("cam", None, LAN_PEER, "get"): up,
            ("cam", tls, "127.0.0.1", "get"): ok, ("cam", tls, LAN_PEER, "get"): rd,
            ("cam", None, "127.0.0.1", "ws"): sw, ("cam", None, LAN_PEER, "ws"): up,
            ("cam", tls, "127.0.0.1", "ws"): sw, ("cam", tls, LAN_PEER, "ws"): up,
            ("ctrl", None, "127.0.0.1", "get"): ok, ("ctrl", None, LAN_PEER, "get"): up,
            ("ctrl", tls, "127.0.0.1", "get"): ok, ("ctrl", tls, LAN_PEER, "get"): rd,
            ("ctrl", None, "127.0.0.1", "ws"): sw, ("ctrl", None, LAN_PEER, "ws"): up,
            ("ctrl", tls, "127.0.0.1", "ws"): sw, ("ctrl", tls, LAN_PEER, "ws"): up,
            ("web", None, "127.0.0.1", "get"): ok, ("web", None, LAN_PEER, "get"): up,
            ("web", tls, "127.0.0.1", "get"): rd, ("web", tls, LAN_PEER, "get"): rd,
            ("web", None, "127.0.0.1", "ws"): sw, ("web", None, LAN_PEER, "ws"): up,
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
        # Only GET /ws with Upgrade: websocket opens a WebSocket; anything else is a page request
        self.assertEqual(out["cam"], "HTTP/1.1 200 OK")
        self.assertEqual(out["ctrl"], "HTTP/1.1 404 Not Found")
        self.assertEqual(out["web"], "HTTP/1.1 200 OK")

    def test_missing_ws_key(self):
        out = {}
        for k in KINDS:
            srv = make_server(k)
            out[k] = handle(srv, k, ws_upgrade(f"/ws?t={srv.session_token}", key=""))
        self.assertEqual(out["cam"], b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
        self.assertEqual(out["ctrl"], b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
        self.assertEqual(status_line(out["web"]), "HTTP/1.1 400 Bad Request")
        self.assertTrue(out["web"].endswith(b"Missing Sec-WebSocket-Key"))

    def test_non_ascii_ws_key(self):
        out = {}
        for k in KINDS:
            srv = make_server(k)
            req = ws_upgrade(f"/ws?t={srv.session_token}", key="").replace(
                b"Sec-WebSocket-Version", b"Sec-WebSocket-Key: \xe9" + RFC_KEY.encode() + b"\r\nSec-WebSocket-Version"
            )
            out[k] = status_line(handle(srv, k, req))
        self.assertEqual(out["cam"], "HTTP/1.1 400 Bad Request")
        self.assertEqual(out["ctrl"], "HTTP/1.1 400 Bad Request")
        self.assertEqual(out["web"], "HTTP/1.1 400 Bad Request")

    def test_bad_token_ws_reply_shapes(self):
        out = {k: handle(make_server(k), k, ws_upgrade("/ws?t=nope")) for k in KINDS}
        self.assertEqual(
            out["cam"],
            b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\n"
            b"Connection: close\r\n\r\nInvalid or expired pairing token",
        )
        for k in ("ctrl", "web"):  # the page must read "session over", not a lost link it would retry forever
            head, _, rest = out[k].partition(b"\r\n\r\n")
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
        # Non-ASCII bytes are dropped from the Location everywhere (the controller used to send nothing)
        self.assertEqual(status_line(out["ctrl"]), "HTTP/1.1 302 Found")
        self.assertIn(b":0/?t=x\r\n", out["ctrl"])

    def test_non_ascii_token(self):
        # A non-ASCII ?t= value is compared as UTF-8 bytes everywhere: 403 and counted by the limiter
        for k in KINDS:
            srv = make_server(k)
            resp = handle(srv, k, http_get("/?t=%C3%A9"))
            self.assertEqual(status_line(resp), "HTTP/1.1 403 Forbidden", k)
            self.assertEqual(len(srv._auth_fail_log["127.0.0.1"]), 1, k)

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

    def test_same_pre_session_timeouts_on_every_server(self):
        import importlib

        modules = {"cam": "sensor.phone_camera", "ctrl": "sensor.phone_controller", "web": "webapp.server"}
        for kind, modname in modules.items():
            mod = importlib.import_module(modname)
            seen = {}
            real_sniff, real_head = mod.sniff_tls, mod.read_request_head

            def sniff(raw, get_ctx, _seen=seen, _real=real_sniff):
                _seen["sock_timeout"] = raw.gettimeout()
                return _real(raw, get_ctx)

            def head(conn, *, total_s, per_recv_s, _seen=seen, _real=real_head, **kw):
                _seen["head"] = (total_s, per_recv_s)
                return _real(conn, total_s=total_s, per_recv_s=per_recv_s, **kw)

            srv = make_server(kind)
            with mock.patch.object(mod, "sniff_tls", sniff), mock.patch.object(mod, "read_request_head", head):
                self.assertEqual(status_line(handle(srv, kind, http_get(f"/?t={srv.session_token}"))), "HTTP/1.1 200 OK")
            self.assertEqual(seen, {"sock_timeout": 5.0, "head": (5.0, 5.0)}, kind)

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
            # Hard cap: the IPs whose latest failure is oldest are evicted, the newest is kept
            self.assertEqual(len(srv._auth_fail_log), 257, kind)
            self.assertIn("127.0.0.1", srv._auth_fail_log, kind)
            self.assertNotIn("10.0.0.0", srv._auth_fail_log, kind)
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
        want = {"cam": 125, "ctrl": 125, "web": 125}  # a control frame carries at most 125 bytes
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

    def test_unmasked_header_closes_without_waiting_for_its_length(self):
        for kind in KINDS:
            _, sess, _, _ = self._session(kind)
            self.assertTrue(sess.wait_for(welcome_seen(kind)), kind)
            sess.send(b"\x82\x7f")  # unmasked, 64-bit length announced but never sent
            self.assertTrue(sess.wait_closed(1.5), kind)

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
        # A new data frame restarts reassembly, so the continuation that follows is an orphan and closes
        for kind in KINDS:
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

    def test_camera_frames_queued_after_a_disconnect_still_precede_the_close(self):
        srv, sess, _, _ = self._session("cam")
        self.assertTrue(sess.wait_for(welcome_seen("cam")))
        box = srv._ws_box
        sock = box.owner
        self.assertIsNotNone(sock)
        box.drain = lambda s: True  # hold the session's sends while both requests are queued
        srv.disconnect_client(rotate_token=False)
        srv._ws_send_frame_locked(sock, 0x01, b'{"late":1}')
        del box.drain
        self.assertTrue(sess.wait_closed())
        self.assertEqual(
            sess.frames[-3:],
            [(True, 0x01, b'{"late":1}'), (True, 0x01, b'{"type": "disconnect"}'), (True, 0x08, b"\x0f\xa1")],
        )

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
    """
    One-shot Legacy Lab WS mock: answers the upgrade, then writes `script` bytes once per connection.

    Like Legacy Lab.exe (Mongoose), the 101 reply carries the RFC 6455 Sec-WebSocket-Accept of the
    client's key. `accept` overrides it: a string is sent as is, "" leaves the header out.
    """

    def __init__(self, script: bytes = b"", status: bytes = b"HTTP/1.1 101 Switching Protocols",
                 accept: Optional[str] = None) -> None:
        self.script, self.status, self.accept = script, status, accept
        self.accept_header = "Sec-WebSocket-Accept"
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
            accept = self.accept
            if accept is None:
                key = ""
                for line in req.decode("latin-1").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
            accept_line = f"{self.accept_header}: {accept}\r\n".encode("latin-1") if accept else b""
            conn.sendall(
                self.status + b"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" + accept_line + b"\r\n" + self.script
            )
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

    def test_upgrade_reply_head_is_capped_at_16_kib(self):
        srv = _ScriptedLegacyLab(status=b"HTTP/1.1 101 Switching Protocols\r\nX-Pad: " + b"a" * 20000)
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error == "Legacy Lab WS upgrade header too large", 3.0))
        self.assertFalse(cli.connected)

    def test_non_101_status_is_rejected(self):
        srv = _ScriptedLegacyLab(status=b"HTTP/1.1 403 Forbidden")
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.last_error.startswith("Legacy Lab WS rejected"), 3.0))
        self.assertEqual(cli.last_error, "Legacy Lab WS rejected: HTTP/1.1 403 Forbidden")

    def test_wrong_or_missing_accept_fails_the_handshake(self):
        hello_sent = []
        for accept in ("AAAAAAAAAAAAAAAAAAAAAAAAAAA=", ""):
            srv = _ScriptedLegacyLab(accept=accept)
            cli = self._client(srv)
            self.assertTrue(
                poll(lambda c=cli: c.last_error == "Legacy Lab WS upgrade: bad Sec-WebSocket-Accept", 3.0),
                (accept, cli.last_error),
            )
            self.assertFalse(cli.connected)
            hello_sent.append(any(op == 0x01 for op, _, _ in srv.client_frames))
        self.assertEqual(hello_sent, [False, False])

    def test_accept_header_is_matched_case_insensitively(self):
        cont = json.dumps({"__class": "JD_PhoneDataCmdHandshakeContinue", "phoneID": 2}).encode()
        srv = _ScriptedLegacyLab(_server_frame(0x01, cont))
        srv.accept_header = "sec-websocket-accept"
        cli = self._client(srv)
        self.assertTrue(poll(lambda: cli.phone_id == 2, 3.0), cli.last_error)



# ============================================================================= sensor/lan_wss.py
class TestLanWssModule(unittest.TestCase):
    def test_module_imports_nothing_from_webapp_ui_or_skalitz(self):
        import ast
        from pathlib import Path

        src = (Path(__file__).resolve().parent.parent / "sensor" / "lan_wss.py").read_text(encoding="utf-8")
        roots = set()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        for forbidden in ("webapp", "ui", "skalitz", "PySide6", "mediapipe", "ctypes", "pose_backends", "cv2"):
            self.assertNotIn(forbidden, roots)
        self.assertNotIn("session_logger", src)

    def test_sensor_package_exposes_lan_wss_lazily(self):
        import subprocess
        import sys
        from pathlib import Path

        code = (
            "import sys, sensor\n"
            "assert 'lan_wss' in sensor._LAZY_SUBMODULES\n"
            "assert 'sensor.lan_wss' not in sys.modules, 'import sensor must not load lan_wss'\n"
            "mod = sensor.lan_wss\n"
            "assert mod is sys.modules['sensor.lan_wss'] and callable(mod.encode_frame)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_encode_parse_round_trip(self):
        from sensor import lan_wss as w

        for n in (0, 1, 125, 126, 65535, 65536, 70000):
            payload = os.urandom(n)
            for key in (None, b"\x01\x02\x03\x04"):
                fr = w.encode_frame(0x02, payload, mask_key=key)
                h = w.parse_frame_header(fr)
                self.assertEqual((h.fin, h.opcode, h.masked, h.length), (True, 0x02, key is not None, n))
                self.assertEqual(h.mask_key, key)
                body = fr[h.header_len:]
                self.assertEqual(w.unmask(body, key) if key else body, payload)
                for cut in range(0, min(h.header_len - (4 if key else 0), 10)):
                    self.assertIsNone(w.parse_frame_header(fr[:cut]))
        h = w.parse_frame_header(b"\x81\x85\x01\x02")
        self.assertEqual((h.length, h.header_len, h.mask_key), (5, 6, None))
        self.assertEqual(w.encode_frame(0x01, b"ab", fin=False)[:1], b"\x01")

    def test_numpy_unmask_matches_the_generator(self):
        from sensor import lan_wss as w

        key = b"\xa1\x02\x7f\xee"
        for n in list(range(0, 300)) + [70000]:
            p = os.urandom(n)
            want = bytes(b ^ key[i & 3] for i, b in enumerate(p))
            self.assertEqual(w.unmask(p, key), want)
            buf = bytearray(p)
            arr = w.unmask_inplace(buf, key)
            self.assertEqual(bytes(buf), want)
            self.assertEqual(arr.tobytes(), want)
        self.assertEqual(w.pong_payload(bytes(200)), bytes(125))
        self.assertEqual(w.close_payload(4401, b"x"), b"\x11\x31x")

    def test_accept_and_switching_protocols(self):
        from sensor import lan_wss as w

        self.assertEqual(w.ws_accept(RFC_KEY), RFC_ACCEPT)
        with self.assertRaises(UnicodeEncodeError):
            w.ws_accept("\u00e9")
        self.assertEqual(w.ws_accept("\u00e9" + RFC_KEY, errors="ignore"), RFC_ACCEPT)
        self.assertEqual(
            w.ws_switching_protocols("abc"),
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            b"Sec-WebSocket-Accept: abc\r\n\r\n",
        )

    def test_message_assembler_matrices(self):
        from sensor.lan_wss import MessageAssembler, WsProtocolError

        cam = MessageAssembler(8)
        self.assertEqual(cam.feed(True, 0x02, b"ab"), (0x02, b"ab"))
        self.assertIsNone(cam.feed(False, 0x01, b"ab"))
        self.assertTrue(cam.fragmenting)
        self.assertIsNone(cam.feed(False, 0x00, b"cd"))
        self.assertEqual(cam.feed(True, 0x00, b"ef"), (0x01, b"abcdef"))
        self.assertFalse(cam.fragmenting)
        self.assertIsNone(cam.feed(True, 0x03, b"?"))
        with self.assertRaisesRegex(WsProtocolError, "Unexpected WS continuation frame"):
            cam.feed(True, 0x00, b"x")
        cam.feed(False, 0x02, b"abcde")
        with self.assertRaisesRegex(WsProtocolError, "Fragmented WS message exceeded limit"):
            cam.feed(True, 0x00, b"fghi")
        restart = MessageAssembler(64)
        restart.feed(False, 0x01, b"old")
        self.assertEqual(restart.feed(True, 0x01, b"new"), (0x01, b"new"))
        self.assertIsInstance(ConnectionError("x"), Exception)
        self.assertTrue(issubclass(WsProtocolError, ConnectionError))

    def test_auth_failure_limiter_both_policies(self):
        from sensor.lan_wss import AuthFailureLimiter

        cam = AuthFailureLimiter(window_s=30.0, threshold=15, count_blocked=True, evict_oldest=False)
        res = [cam.register_failure("1.1.1.1", now=100.0 + i) for i in range(17)]
        self.assertEqual(res, [False] * 15 + [True, True])
        self.assertEqual(len(cam.log["1.1.1.1"]), 17)
        self.assertFalse(cam.register_failure("1.1.1.1", now=200.0))

        web = AuthFailureLimiter(window_s=60.0, threshold=10, count_blocked=False, evict_oldest=True)
        res = [web.register_failure("2.2.2.2", now=100.0 + i) for i in range(12)]
        self.assertEqual(res, [False] * 10 + [True, True])
        self.assertEqual(len(web.log["2.2.2.2"]), 10)
        self.assertFalse(web.is_limited("2.2.2.2", now=1000.0))
        self.assertNotIn("2.2.2.2", web.log)

        for i in range(300):
            web.record(f"10.0.{i // 256}.{i % 256}", now=500.0 + i)
        self.assertLessEqual(len(web.log), 257)
        self.assertNotIn("10.0.0.0", web.log)
        self.assertIn("10.0.1.43", web.log)

        before = cam.log
        for i in range(300):
            cam.log[f"10.9.{i // 256}.{i % 256}"] = [1.0]
        cam.record("3.3.3.3", now=1000.0)
        self.assertIsNot(cam.log, before)
        self.assertEqual(list(cam.log), ["3.3.3.3"])
        cam.clear()
        self.assertEqual(cam.log, {})

    def test_parse_request_head_modes(self):
        from sensor.lan_wss import parse_request_head

        raw = b"GET /ws?t=abc&cid=%20x%20 HTTP/1.1\r\nUpgrade: WebSocket\r\nX-A: 1\r\nx-a: 2\r\n\r\nLEFT"
        req = parse_request_head(raw)
        self.assertEqual((req.method, req.raw_path, req.path), ("GET", "/ws?t=abc&cid=%20x%20", "/ws"))
        self.assertEqual((req.arg("t"), req.arg("cid"), req.arg("nope")), ("abc", " x ", ""))
        self.assertEqual(req.headers["x-a"], "2")
        self.assertTrue(req.is_ws_upgrade)
        self.assertEqual(req.leftover, b"LEFT")
        self.assertIsNone(parse_request_head(b"GET\r\n\r\n"))
        self.assertEqual(parse_request_head(b"GET\r\n\r\n", lenient_request_line=True).raw_path, "/")
        self.assertEqual(parse_request_head(b"GET  /x HTTP/1.1\r\n\r\n").raw_path, "/")
        self.assertEqual(parse_request_head(b"GET  /x HTTP/1.1\r\n\r\n", lenient_request_line=True).raw_path, "/x")
        for target in (b"//evil.example/p", b"http://evil/", b"x"):
            self.assertEqual(parse_request_head(b"GET " + target + b" HTTP/1.1\r\n\r\n").raw_path, "/")
        self.assertEqual(parse_request_head(b"GET /\xe9 H\r\n\r\n").raw_path, "/\u00e9")
        self.assertEqual(parse_request_head(b"GET /\xe9 H\r\n\r\n", encoding="utf-8", errors="ignore").raw_path, "/")

    def test_token_redirect_and_response_builders(self):
        from sensor.lan_wss import http_response, https_redirect, token_matches

        self.assertTrue(token_matches("abc", "abc"))
        self.assertFalse(token_matches("abd", "abc"))
        self.assertFalse(token_matches("", "abc"))
        self.assertFalse(token_matches("\u00e9", "abc"))
        self.assertEqual(
            https_redirect("10.0.0.2", 8443, "/a\r\nX: y\u00e9"),
            b"HTTP/1.1 302 Found\r\nLocation: https://10.0.0.2:8443/aX: y\r\nCache-Control: no-store\r\n"
            b"Content-Length: 0\r\nConnection: close\r\n\r\n",
        )
        with self.assertRaises(UnicodeEncodeError):
            https_redirect("10.0.0.2", 1, "/\u00e9", errors="strict")
        self.assertEqual(
            http_response(429, "Too Many Requests", [("Retry-After", 30), ("Content-Length", 0)]),
            b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 30\r\nContent-Length: 0\r\n\r\n",
        )
        self.assertEqual(http_response(200, "OK", [("X", "a\r\nb")], b"body"), b"HTTP/1.1 200 OK\r\nX: ab\r\n\r\nbody")

    def test_read_request_head_statuses(self):
        from sensor import lan_wss as w

        def run(data: bytes, *, shut: bool = True, total: float = 2.0, per: float = 2.0):
            a, b = socket.socketpair()
            try:
                if data:
                    a.sendall(data)
                if shut:
                    a.shutdown(socket.SHUT_WR)
                try:
                    return w.read_request_head(b, total_s=total, per_recv_s=per)
                except socket.timeout:
                    return "recv_timeout", b""
            finally:
                a.close()
                b.close()

        self.assertEqual(run(b"GET / HTTP/1.1\r\n\r\nX"), (w.HEAD_OK, b"GET / HTTP/1.1\r\n\r\nX"))
        self.assertEqual(run(b""), (w.HEAD_EMPTY, b""))
        self.assertEqual(run(b"GET /"), (w.HEAD_PARTIAL_EOF, b"GET /"))
        self.assertEqual(run(b"a" * 16384, shut=False)[0], w.HEAD_TOO_LARGE)
        # The total deadline only shows up as HEAD_TIMEOUT when bytes keep trickling in
        class _Drip:
            def settimeout(self, t):
                pass

            def recv(self, n):
                time.sleep(0.06)
                return b"x"

        status, data = w.read_request_head(_Drip(), total_s=0.2, per_recv_s=1.0)
        self.assertEqual(status, w.HEAD_TIMEOUT)
        self.assertTrue(data and set(data) == {ord("x")})
        self.assertEqual(run(b"GET /", shut=False, total=2.0, per=0.1)[0], "recv_timeout")

    def _reader(self, sock, **kw):
        from sensor.lan_wss import BufferedWsReader

        opts = dict(drain=lambda: True, deadline_s=0.05, reset_deadline_on_progress=False,
                    raise_on_deadline=True, poll_s=lambda: 0.005, min_read=4096)
        opts.update(kw)
        return BufferedWsReader(sock, b"ab", **opts)

    def test_buffered_reader_deadline_modes(self):
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        r = self._reader(b)
        self.assertEqual(r.recv_exact(0), b"")
        self.assertEqual(r.recv_exact(0, as_bytearray=True), bytearray())
        self.assertEqual(r.recv_exact(1), b"a")
        self.assertEqual(r.buffered, 1)
        t0 = time.monotonic()
        with self.assertRaises(socket.timeout):
            r.recv_exact(5)
        self.assertLess(time.monotonic() - t0, 1.0)
        r2 = self._reader(b, raise_on_deadline=False)
        self.assertIsNone(r2.recv_exact(5))
        # Progress resets the deadline: three chunks 30 ms apart beat a 50 ms deadline
        r3 = self._reader(b, raise_on_deadline=False, reset_deadline_on_progress=True)

        def feed():
            for _ in range(3):
                time.sleep(0.03)
                a.sendall(b"x")

        th = threading.Thread(target=feed)
        th.start()
        self.assertEqual(r3.recv_exact(5), b"abxxx")
        th.join()
        out = self._reader(b).recv_exact(2, as_bytearray=True)
        self.assertIsInstance(out, bytearray)
        self.assertIsNone(self._reader(b, drain=lambda: False).recv_exact(5))
        a.close()
        self.assertIsNone(self._reader(b, deadline_s=1.0).recv_exact(5))

    def test_read_client_frame_idle_vs_mid_frame(self):
        from sensor.lan_wss import WsMidFrameTimeout, read_client_frame

        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        r = self._reader(b)
        r.buf.clear()
        with self.assertRaises(socket.timeout):
            read_client_frame(r, max_len=100, check_mask_first=True)
        a.sendall(mframe(0x01, b"hello")[:4])
        with self.assertRaises(WsMidFrameTimeout):
            read_client_frame(r, max_len=100, check_mask_first=True)
        r.buf.clear()
        a.sendall(mframe(0x01, b"hello"))
        self.assertEqual(read_client_frame(r, max_len=100, check_mask_first=True), (True, 0x01, b"hello"))
        a.sendall(mframe(0x02, b"jpeg"))
        fin, op, arr = read_client_frame(r, max_len=100, check_mask_first=False, inplace_binary=lambda f, o: o == 2)
        self.assertIsInstance(arr, np.ndarray)
        self.assertEqual(arr.tobytes(), b"jpeg")
        a.sendall(mframe(0x02, b""))
        self.assertEqual(read_client_frame(r, max_len=100, check_mask_first=False, inplace_binary=lambda f, o: True)[2], b"")
        a.sendall(mframe(0x01, b"x" * 101))
        self.assertIsNone(read_client_frame(r, max_len=100, check_mask_first=False))
        r.buf.clear()
        a.sendall(mframe(0x01, b"x" * 200, masked=False)[:2])
        self.assertIsNone(read_client_frame(r, max_len=1000, check_mask_first=True))
        a.sendall(mframe(0x01, b"x" * 200, masked=False)[:4])
        self.assertIsNone(read_client_frame(r, max_len=1000, check_mask_first=False))

    def test_outbox_claim_enqueue_close_and_drain_order(self):
        from sensor.lan_wss import WsOutbox

        class _Sock:
            def __init__(self):
                self.sent = []

            def sendall(self, b):
                self.sent.append(b)

        s, other = _Sock(), _Sock()
        box = WsOutbox(maxlen=2)
        self.assertFalse(box.drain(s))
        self.assertFalse(box.enqueue(b"n", accept=lambda: box.owner is s))
        box.claim(s)
        self.assertTrue(box.is_owner(s))
        self.assertTrue(box.enqueue(b"1", accept=lambda: box.owner is s))
        self.assertTrue(box.drain(s))
        self.assertEqual(s.sent, [b"1"])
        self.assertFalse(box.request_close(other, [b"C"]))
        self.assertTrue(box.request_close(other, [b"C"], also_if=lambda: True))
        self.assertTrue(box.request_close(s, [b"K", b"C"]))
        box.enqueue(b"2", accept=lambda: True)
        box.enqueue(b"3", accept=lambda: True)
        box.enqueue(b"4", accept=lambda: True)  # maxlen=2 drops the oldest queued frame, never a close frame
        self.assertFalse(box.drain(s))
        self.assertEqual(s.sent, [b"1", b"3", b"4", b"K", b"C"])
        self.assertFalse(box.drain(s))
        self.assertEqual(len(s.sent), 5)
        box.enqueue(b"after", accept=lambda: True)
        self.assertFalse(box.drain(s))
        self.assertEqual(len(s.sent), 5, "the Close stays the last frame the socket gets")
        box.clear_frames()
        box.release(other, clear_frames=True)
        self.assertTrue(box.is_owner(s))
        box.enqueue(b"5", accept=lambda: True)
        box.release(s, clear_frames=False)
        self.assertIsNone(box.owner)
        self.assertEqual(list(box.frames), [b"5"])
        box.claim(s)
        self.assertEqual(list(box.frames), [])
        box.request_close(s, [b"C"])
        box.enqueue(b"late", accept=lambda: True)
        self.assertFalse(box.drain(s))
        self.assertEqual(s.sent[-2:], [b"late", b"C"])
        box.release(s, clear_frames=True)
        self.assertFalse(box.close_requested)

    def test_fallback_ports_never_take_a_sibling_servers_default(self):
        from sensor.lan_wss import LAN_SERVER_PORTS, fallback_ports

        self.assertEqual(LAN_SERVER_PORTS, (8443, 8444, 8445))
        self.assertEqual(fallback_ports(8443), [8443, 0])                    # camera (was 8443, 8444, 8445, 0)
        self.assertEqual(fallback_ports(8444, [8445, 8446]), [8444, 8446, 0])  # controller (was 8444-8446, 0)
        self.assertEqual(fallback_ports(9000, [9001, 9002]), [9000, 9001, 9002, 0])
        self.assertEqual(fallback_ports(0, [1, 2]), [0])

    def test_camera_with_a_busy_port_falls_back_to_an_ephemeral_one(self):
        from sensor.phone_camera import PhoneCameraServer

        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        self.addCleanup(busy.close)
        srv = PhoneCameraServer(port=busy.getsockname()[1])
        self.assertTrue(srv.start(bind_host="127.0.0.1"))
        self.addCleanup(srv.stop)
        self.assertNotEqual(srv.actual_port, busy.getsockname()[1])
        self.assertNotIn(srv.actual_port, (8443, 8444, 8445))

    def test_controller_and_webapp_bind_loopback_on_request(self):
        import inspect

        from sensor.phone_controller import PhoneControllerServer
        from webapp.server import PhoneWebAppServer

        for cls in (PhoneControllerServer, PhoneWebAppServer):
            param = inspect.signature(cls.start).parameters["bind_host"]
            self.assertEqual(param.default, "0.0.0.0", cls.__name__)  # production default: every interface
            self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY, cls.__name__)
            srv = cls(port=0)
            self.assertTrue(srv.start(bind_host="127.0.0.1"))
            try:
                self.assertEqual(srv._server_sock.getsockname()[0], "127.0.0.1", cls.__name__)
                self.assertGreater(srv.actual_port, 0)
            finally:
                srv.stop()

    def test_accept_loop_permits(self):
        from sensor.lan_wss import run_accept_loop

        sem = threading.Semaphore(1)
        handled = []
        gate = threading.Event()
        conns = [mock.MagicMock(), mock.MagicMock(), mock.MagicMock()]
        state = {"n": 0}

        class _L:
            def accept(self):
                if state["n"] < len(conns):
                    state["n"] += 1
                    return conns[state["n"] - 1], ("127.0.0.1", state["n"])
                raise OSError("closed")

        def handler(conn, addr):
            handled.append(addr)
            gate.wait(2.0)

        run_accept_loop(lambda: _L(), lambda: True, sem, handler, "T")
        self.assertTrue(poll(lambda: len(handled) == 1))
        conns[1].close.assert_called_once()  # over capacity: closed at once
        conns[2].close.assert_called_once()
        gate.set()
        self.assertTrue(poll(lambda: sem._value == 1))
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("limit")):
            state["n"] = 0
            run_accept_loop(lambda: _L(), lambda: True, sem, handler, "T")
        self.assertEqual(sem._value, 1)
        run_accept_loop(lambda: None, lambda: True, sem, handler, "T")
        run_accept_loop(lambda: _L(), lambda: False, sem, handler, "T")


if __name__ == "__main__":
    unittest.main()
