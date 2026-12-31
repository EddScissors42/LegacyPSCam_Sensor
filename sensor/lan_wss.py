"""
Shared LAN HTTPS/WSS primitives for the phone servers and the Legacy Lab WebSocket client.

Used by `sensor/phone_camera.py` (:8443), `sensor/phone_controller.py` (:8444), `webapp/server.py`
(:8445) and the RFC 6455 client codec of `webapp/legacylab_bridge.py`. It lives in `sensor/` because both
sensor servers need it; `webapp/` may import `sensor/`, never the other way round. Standard library plus
numpy only: no Qt, no webapp, no session logger (each server keeps its own logging).

Every place where the servers behave differently is a keyword parameter, so each caller states its own
policy (timeouts, limits, which replies it sends) instead of this module choosing one.
"""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import secrets
import select
import socket
import ssl
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qs, urlsplit

import numpy as np

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
LOOPBACK_ADDRS: Tuple[str, ...] = ("127.0.0.1", "::1")
MAX_HEADER_BYTES = 16384
# Before the WebSocket session: the socket timeout bounds the 1-byte peek and the TLS handshake, then the
# whole request head must arrive within HEAD_DEADLINE_S (same values on every server).
HANDSHAKE_TIMEOUT_S = 5.0
HEAD_DEADLINE_S = 5.0
# Default ports of the phone camera, phone controller and WebApp Controller servers
LAN_SERVER_PORTS: Tuple[int, ...] = (8443, 8444, 8445)

OP_CONT = 0x00
OP_TEXT = 0x01
OP_BINARY = 0x02
OP_CLOSE = 0x08
OP_PING = 0x09
OP_PONG = 0x0A

Payload = Union[bytes, bytearray, memoryview, np.ndarray]


# =============================================================================
# Listener ports, TCP accept loop and TLS sniffing
# =============================================================================

def fallback_ports(preferred: int, extra: Sequence[int] = ()) -> List[int]:
    """
    Ports a server tries in order: `preferred`, then each of `extra` that is not another LAN server's
    default port (so a busy port never takes a sibling's), then 0 (ephemeral). `[0]` when preferred <= 0.
    """
    if int(preferred) <= 0:
        return [0]
    out = [int(preferred)]
    for p in extra:
        p = int(p)
        if p > 0 and p not in LAN_SERVER_PORTS and p not in out:
            out.append(p)
    out.append(0)
    return out


def run_accept_loop(
    get_listener: Callable[[], Optional[socket.socket]],
    is_running: Callable[[], bool],
    sem: threading.Semaphore,
    handler: Callable[[socket.socket, Any], None],
    thread_name: str,
) -> None:
    """
    Accepts connections while `is_running()` and a listener exists, one daemon thread each.

    A connection beyond the semaphore's capacity is closed at once. The permit is released by the
    thread wrapper after `handler` returns, or here if the thread cannot be started.
    """
    while is_running():
        listener = get_listener()
        if listener is None:
            break
        try:
            conn, addr = listener.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        if not sem.acquire(blocking=False):
            try:
                conn.close()
            except Exception:
                pass
            continue
        try:
            threading.Thread(
                target=_run_with_permit,
                args=(sem, handler, conn, addr),
                daemon=True,
                name=thread_name,
            ).start()
        except Exception:
            sem.release()
            try:
                conn.close()
            except Exception:
                pass


def _run_with_permit(sem: threading.Semaphore, handler: Callable[[socket.socket, Any], None],
                     conn: socket.socket, addr: Any) -> None:
    try:
        handler(conn, addr)
    finally:
        sem.release()


def sniff_tls(
    raw: socket.socket,
    get_ssl_ctx: Callable[[], Optional[ssl.SSLContext]],
) -> Tuple[Optional[socket.socket], bool, Optional[ssl.SSLContext]]:
    """
    Peeks one byte: a TLS ClientHello (0x16) is wrapped server-side when a context is available.

    `get_ssl_ctx()` is read once, after the peek. Returns `(conn, is_tls, ctx)`, or
    `(None, False, None)` when the peer closed before sending anything. The TLS handshake runs inside
    `wrap_socket`, bounded by the socket timeout already set on `raw`.
    """
    first = raw.recv(1, socket.MSG_PEEK)
    if not first:
        return None, False, None
    ctx = get_ssl_ctx()
    if first[0] == 0x16 and ctx is not None:
        return ctx.wrap_socket(raw, server_side=True), True, ctx
    return raw, False, ctx


# =============================================================================
# HTTP request head
# =============================================================================

HEAD_OK = "ok"
HEAD_EMPTY = "empty"            # EOF before any byte
HEAD_PARTIAL_EOF = "partial"    # EOF after some bytes, no terminator
HEAD_TIMEOUT = "timeout"        # total deadline passed
HEAD_TOO_LARGE = "too_large"    # max_bytes read without a terminator


def read_request_head(
    conn: socket.socket,
    *,
    total_s: float,
    per_recv_s: float,
    max_bytes: int = MAX_HEADER_BYTES,
    chunk: int = 4096,
) -> Tuple[str, bytes]:
    """
    Reads until `\\r\\n\\r\\n` with a total deadline and a per-recv timeout.

    Returns `(status, data)`; `data` holds every byte read (head plus pipelined leftovers). A recv
    timeout or socket error propagates to the caller. A chunk that crosses `max_bytes` but carries the
    terminator is accepted, as before.
    """
    data = b""
    deadline = time.monotonic() + float(total_s)
    while b"\r\n\r\n" not in data and len(data) < max_bytes:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return HEAD_TIMEOUT, data
        conn.settimeout(min(float(per_recv_s), rem))
        part = conn.recv(chunk)
        if not part:
            return (HEAD_PARTIAL_EOF if data else HEAD_EMPTY), data
        data += part
    if b"\r\n\r\n" in data:
        return HEAD_OK, data
    return HEAD_TOO_LARGE, data


@dataclass
class HttpRequest:
    method: str
    raw_path: str
    path: str
    query: Dict[str, List[str]]
    headers: Dict[str, str]
    leftover: bytes = b""
    request_line: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def arg(self, name: str) -> str:
        """First value of query parameter `name`, or ''."""
        return (self.query.get(name) or [""])[0]

    def header(self, name: str) -> str:
        return self.headers.get(name.lower(), "")

    @property
    def is_ws_upgrade(self) -> bool:
        return self.header("upgrade").lower() == "websocket"


def parse_request_head(
    data: bytes,
    *,
    encoding: str = "latin-1",
    errors: str = "replace",
    lenient_request_line: bool = False,
) -> Optional[HttpRequest]:
    """
    Parses a request head (with or without the trailing blank line) into an HttpRequest.

    Strict mode splits the request line on single spaces and returns None with fewer than two parts.
    Lenient mode splits on any whitespace and serves '/' when the target is missing. A target that does
    not start with '/' or starts with '//' becomes '/' (no protocol-relative redirects).
    """
    head_bytes, _, leftover = bytes(data).partition(b"\r\n\r\n")
    lines = head_bytes.decode(encoding, errors=errors).split("\r\n")
    if lenient_request_line:
        parts = lines[0].split()
        raw_path = parts[1] if len(parts) >= 2 else "/"
    else:
        parts = lines[0].split(" ")
        if len(parts) < 2:
            return None
        raw_path = parts[1]
    if not raw_path.startswith("/") or raw_path.startswith("//"):
        raw_path = "/"
    parsed = urlsplit(raw_path)
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return HttpRequest(
        method=parts[0] if parts else "",
        raw_path=raw_path,
        path=parsed.path or "/",
        query=parse_qs(parsed.query),
        headers=headers,
        leftover=leftover,
        request_line=lines[0],
    )


def token_matches(given: str, expected: str) -> bool:
    """Constant-time token check on UTF-8 bytes (str compare_digest raises for non-ASCII input)."""
    if not given or not expected:
        return False
    return secrets.compare_digest(str(given).encode("utf-8"), str(expected).encode("utf-8"))


def ws_origin_allowed(
    origin: str,
    *,
    allowed_hosts: Iterable[str] = (),
    expected_port: Optional[int] = None,
    require_https: bool = False,
) -> bool:
    """
    Validates a browser WebSocket `Origin` header to block Cross-Site WebSocket Hijacking (CSWSH).

    - Missing/empty `Origin` returns True (non-browser clients and loopback test sockets omit it).
    - Present `Origin` must use `https` (or `http` when `require_https=False`), match `expected_port`
      (when > 0), and resolve to loopback, localhost, this machine's hostname (`.local`), or one of
      `allowed_hosts`.
    """
    raw = str(origin or "").strip()
    if not raw:
        return True
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if require_https:
        if scheme != "https":
            return False
    elif scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        port = 443 if scheme == "https" else 80
    if expected_port is not None and int(expected_port) > 0 and port != int(expected_port):
        return False

    valid_hosts = {"localhost", "127.0.0.1", "::1"}
    try:
        local_name = socket.gethostname().strip().lower()
        if local_name:
            valid_hosts.add(local_name)
            valid_hosts.add(f"{local_name}.local")
    except Exception:
        pass
    for h in allowed_hosts:
        h_clean = str(h or "").strip().lower().strip("[]")
        if h_clean and h_clean not in ("0.0.0.0", "::"):
            valid_hosts.add(h_clean)
    return host in valid_hosts


def http_response(
    status: int,
    reason: str,
    headers: Iterable[Tuple[str, Any]] = (),
    body: bytes = b"",
) -> bytes:
    """Builds `HTTP/1.1 <status> <reason>` plus headers in the given order, a blank line and `body`."""
    head = f"HTTP/1.1 {int(status)} {reason}\r\n"
    for name, value in headers:
        head += f"{name}: {str(value).replace(chr(13), '').replace(chr(10), '')}\r\n"
    return (head + "\r\n").encode("ascii", errors="ignore") + bytes(body)


def https_redirect(local_ip: str, port: int, raw_path: str, *, errors: str = "ignore") -> bytes:
    """
    Non-cached 302 to `https://<our LAN IP>:<port><raw_path>`. The untrusted Host header is never
    reflected and CR/LF are stripped. With errors='strict' a non-ASCII path raises UnicodeEncodeError.
    """
    safe_loc = f"https://{local_ip}:{port}{raw_path}".replace("\r", "").replace("\n", "")
    return (
        "HTTP/1.1 302 Found\r\n"
        f"Location: {safe_loc}\r\n"
        "Cache-Control: no-store\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii", errors=errors)


class AuthFailureLimiter:
    """
    Per-IP bad-token limiter over a sliding window.

    `register_failure(ip)` records one failure and returns True when the caller must answer 429:
      - count_blocked=True: the failure is always recorded, then 429 once more than `threshold` sit in the
        window (so a peer that keeps trying stays locked out);
      - count_blocked=False: 429 while `threshold` failures already sit in the window, and a blocked
        attempt is not recorded.
    Once the log holds more than `cap` IPs, expired entries are pruned by REPLACING `log` with a new
    dict; with evict_oldest=True the IPs whose latest failure is oldest are then dropped down to `cap`.
    """

    def __init__(
        self,
        *,
        window_s: float,
        threshold: int,
        count_blocked: bool,
        evict_oldest: bool,
        cap: int = 256,
        lock: Optional[Any] = None,
    ) -> None:
        self.window_s = float(window_s)
        self.threshold = int(threshold)
        self.count_blocked = bool(count_blocked)
        self.evict_oldest = bool(evict_oldest)
        self.cap = int(cap)
        self.lock = lock if lock is not None else threading.RLock()
        self.log: Dict[str, List[float]] = {}

    def clear(self) -> None:
        with self.lock:
            self.log.clear()

    def _fresh(self, times: Sequence[float], now: float) -> List[float]:
        return [t for t in times if (now - t) < self.window_s]

    def is_limited(self, ip: str, now: Optional[float] = None) -> bool:
        """True while `threshold` failures sit in the window; prunes this IP's own history."""
        now = time.monotonic() if now is None else float(now)
        with self.lock:
            hist = self._fresh(self.log.get(ip, []), now)
            if hist:
                self.log[ip] = hist
            else:
                self.log.pop(ip, None)
            return len(hist) >= self.threshold

    def record(self, ip: str, now: Optional[float] = None) -> int:
        """Records one failure and returns how many sit in the window for `ip`."""
        now = time.monotonic() if now is None else float(now)
        with self.lock:
            if len(self.log) > self.cap:
                self.log = {k: v for k, times in self.log.items() if (v := self._fresh(times, now))}
                if self.evict_oldest:
                    while len(self.log) > self.cap:
                        oldest_ip = min(self.log, key=lambda k: self.log[k][-1])
                        self.log.pop(oldest_ip, None)
            hist = self._fresh(self.log.get(ip, []), now)
            hist.append(now)
            self.log[ip] = hist
            return len(hist)

    def register_failure(self, ip: str, now: Optional[float] = None) -> bool:
        """Applies the policy for one bad token; True means the caller answers 429."""
        if self.count_blocked:
            return self.record(ip, now) > self.threshold
        if self.is_limited(ip, now):
            return True
        self.record(ip, now)
        return False


# =============================================================================
# WebSocket handshake and frame codec
# =============================================================================

def ws_accept(key: str, *, errors: str = "strict") -> str:
    """RFC 6455 Sec-WebSocket-Accept. With errors='strict' a non-ASCII key raises UnicodeEncodeError."""
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii", errors)).digest()).decode("ascii")


def ws_switching_protocols(accept: str) -> bytes:
    return (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ).encode("ascii")


def unmask(payload: Payload, key: bytes) -> bytes:
    """XORs `payload` with the 4-byte mask key (numpy, returns new bytes)."""
    if len(payload) == 0:
        return b""
    arr = np.frombuffer(payload, dtype=np.uint8).copy()
    _xor_mask(arr, key)
    return arr.tobytes()


def unmask_inplace(buf: bytearray, key: bytes) -> np.ndarray:
    """XORs `buf` in place and returns a uint8 view that aliases it (no copy)."""
    arr = np.frombuffer(buf, dtype=np.uint8)
    _xor_mask(arr, key)
    return arr


def _xor_mask(arr: np.ndarray, key: bytes) -> None:
    arr[0::4] ^= key[0]
    arr[1::4] ^= key[1]
    arr[2::4] ^= key[2]
    arr[3::4] ^= key[3]


def encode_frame(opcode: int, payload: Payload = b"", *, mask_key: Optional[bytes] = None, fin: bool = True) -> bytes:
    """
    One RFC 6455 frame. Server frames are unmasked; pass `mask_key` (4 bytes) for a client frame.
    """
    data = bytes(payload)
    n = len(data)
    mbit = 0x80 if mask_key is not None else 0x00
    hdr = bytearray([(0x80 if fin else 0x00) | (opcode & 0x0F)])
    if n < 126:
        hdr.append(mbit | n)
    elif n < 65536:
        hdr.append(mbit | 126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(mbit | 127)
        hdr.extend(struct.pack("!Q", n))
    if mask_key is None:
        return bytes(hdr) + data
    hdr.extend(mask_key)
    return bytes(hdr) + unmask(data, mask_key)


def close_payload(code: int, reason: bytes = b"") -> bytes:
    return struct.pack("!H", int(code)) + bytes(reason)


def pong_payload(payload: Payload) -> bytes:
    """A Pong echoes at most 125 bytes (the control-frame limit)."""
    return bytes(payload[:125])


class FrameHeader(NamedTuple):
    fin: bool
    opcode: int
    masked: bool
    length: int
    header_len: int            # bytes before the payload, mask key included
    mask_key: Optional[bytes]  # None if unmasked or not yet buffered


def parse_frame_header(buf: Union[bytes, bytearray]) -> Optional[FrameHeader]:
    """
    Parses a frame header at the start of `buf` (non-blocking clients). Returns None until the length
    field is complete; the mask key is filled in once its 4 bytes are buffered.
    """
    if len(buf) < 2:
        return None
    b0, b1 = buf[0], buf[1]
    ln = b1 & 0x7F
    pos = 2
    if ln == 126:
        if len(buf) < 4:
            return None
        ln = struct.unpack("!H", bytes(buf[2:4]))[0]
        pos = 4
    elif ln == 127:
        if len(buf) < 10:
            return None
        ln = struct.unpack("!Q", bytes(buf[2:10]))[0]
        pos = 10
    masked = bool(b1 & 0x80)
    key: Optional[bytes] = None
    if masked:
        if len(buf) >= pos + 4:
            key = bytes(buf[pos:pos + 4])
        pos += 4
    return FrameHeader(bool(b0 & 0x80), b0 & 0x0F, masked, ln, pos, key)


class WsProtocolError(ConnectionError):
    """A peer broke RFC 6455 framing badly enough that the connection must end."""


class MessageAssembler:
    """
    Reassembles fragmented data messages. Control frames are the caller's job (feed them nothing).

    `feed()` returns `(opcode, payload)` for a complete text or binary message, None while one is in
    progress or for an unknown opcode, and raises WsProtocolError when the connection must close (a
    continuation with no start, or a message longer than `max_bytes`). A new data frame in the middle of
    a fragmented message restarts reassembly. An unfragmented message is returned as given (no copy); a
    reassembled one as bytes.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self._op: Optional[int] = None
        self._buf = bytearray()

    @property
    def fragmenting(self) -> bool:
        return self._op is not None

    def feed(self, fin: bool, opcode: int, payload: Payload) -> Optional[Tuple[int, Payload]]:
        if opcode in (OP_TEXT, OP_BINARY):
            if not fin:
                self._op = opcode
                self._buf = bytearray(payload)
                return None
            self._op = None
            self._buf.clear()
            return opcode, payload
        if opcode == OP_CONT:
            if self._op is None:
                raise WsProtocolError("Unexpected WS continuation frame")
            if len(self._buf) + len(payload) > self.max_bytes:
                raise WsProtocolError("Fragmented WS message exceeded limit")
            self._buf.extend(payload)
            if not fin:
                return None
            op, data = self._op, bytes(self._buf)
            self._op = None
            self._buf.clear()
            return op, data
        return None


# =============================================================================
# Single-owner outbox and buffered reads (server sessions)
# =============================================================================

class WsOutbox:
    """
    Frames for a socket that one session thread owns. OpenSSL objects are not safe for a concurrent
    recv() and sendall(), so other threads enqueue and the owner sends from `drain()`.

    A close request is kept apart from the queue: `drain()` sends pending frames first, then the close
    frames, and returns False so the owner ends the session. Frames queued after the close request
    therefore still go out before the Close frame, and the bounded queue never drops a close frame.
    """

    def __init__(self, maxlen: int) -> None:
        self.lock = threading.Lock()
        self.owner: Optional[socket.socket] = None
        self.frames: Deque[bytes] = deque(maxlen=int(maxlen))
        self.close_frames: List[bytes] = []
        self.close_requested: bool = False
        self.close_sent: bool = False

    def claim(self, sock: socket.socket) -> None:
        with self.lock:
            self.owner = sock
            self.close_requested = False
            self.close_sent = False
            self.close_frames = []
            self.frames.clear()

    def release(self, sock: socket.socket, *, clear_frames: bool) -> None:
        with self.lock:
            if self.owner is sock:
                self.owner = None
                self.close_requested = False
                self.close_sent = False
                self.close_frames = []
                if clear_frames:
                    self.frames.clear()

    def is_owner(self, sock: Optional[socket.socket]) -> bool:
        with self.lock:
            return sock is not None and self.owner is sock

    def enqueue(self, frame: bytes, *, accept: Callable[[], bool]) -> bool:
        """Queues `frame` if `accept()` (evaluated under the lock) holds."""
        with self.lock:
            if not accept():
                return False
            self.frames.append(frame)
            return True

    def request_close(
        self,
        sock: socket.socket,
        frames: Sequence[bytes],
        *,
        also_if: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Asks the owner of `sock` to send `frames` and end; False if `sock` is not owned (send directly)."""
        with self.lock:
            if self.owner is sock or (also_if is not None and also_if()):
                self.close_frames = list(frames)
                self.close_requested = True
                return True
            return False

    def clear_frames(self) -> None:
        with self.lock:
            self.frames.clear()

    def drain(self, sock: socket.socket) -> bool:
        """Sends what is queued for `sock`. False means stop: not the owner, a send failed or a close."""
        with self.lock:
            if self.owner is not sock or self.close_sent:
                return False
            pending = list(self.frames)
            self.frames.clear()
            close_after = self.close_requested
            close_frames = self.close_frames
            self.close_frames = []
            if close_after:
                # The Close is the last frame this socket gets: later drains send nothing.
                self.close_sent = True
        for fr in pending:
            try:
                sock.sendall(fr)
            except Exception:
                return False
        if close_after:
            for fr in close_frames:
                try:
                    sock.sendall(fr)
                except Exception:
                    break
            return False
        return True


def send_replaced(sock: socket.socket) -> None:
    """Last word to a page whose place was taken by another one. Without it that page came back and took it again."""
    try:
        sock.settimeout(1.0)
        sock.sendall(encode_frame(OP_CLOSE, close_payload(4410, b"Opened on another page")))
    except Exception:
        pass


class WsMidFrameTimeout(Exception):
    """The peer stalled inside a frame (not between frames); the session ends."""


class BufferedWsReader:
    """
    Exact reads over a read-ahead buffer. Before each wait it drains the outbox, and it treats bytes
    already decrypted inside an SSLSocket (`pending()`) as readable, since select() cannot see them.

    raise_on_deadline=True: each `recv_exact` call gets `deadline_s`, checked before every poll, and
    raises socket.timeout('ws recv idle'). False: the deadline is checked after an empty poll and
    `recv_exact` returns None. reset_deadline_on_progress restarts the deadline after every chunk.
    `recv_exact` returns None on EOF, a select() error or when `drain()` says stop.
    """

    def __init__(
        self,
        sock: socket.socket,
        initial: bytes = b"",
        *,
        drain: Callable[[], bool],
        deadline_s: float,
        reset_deadline_on_progress: bool,
        raise_on_deadline: bool,
        poll_s: Callable[[], float],
        min_read: int,
    ) -> None:
        self.sock = sock
        self.buf = bytearray(initial)
        self._drain = drain
        self.deadline_s = float(deadline_s)
        self.reset_deadline_on_progress = bool(reset_deadline_on_progress)
        self.raise_on_deadline = bool(raise_on_deadline)
        self._poll_s = poll_s
        self.min_read = int(min_read)

    @property
    def buffered(self) -> int:
        return len(self.buf)

    def _ssl_pending(self) -> bool:
        return bool(getattr(self.sock, "pending", lambda: 0)())

    def recv_exact(self, n: int, as_bytearray: bool = False) -> Optional[Union[bytes, bytearray]]:
        if n == 0:
            return bytearray() if as_bytearray else b""
        buf = self.buf
        deadline = time.perf_counter() + self.deadline_s
        while len(buf) < n:
            if not self._drain():
                return None
            if not self._ssl_pending():
                if self.raise_on_deadline:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        raise socket.timeout("ws recv idle")
                    wait_s = min(self._poll_s(), rem)
                else:
                    wait_s = self._poll_s()
                try:
                    rlist, _, _ = select.select([self.sock], [], [], wait_s)
                except (OSError, ValueError):
                    return None
                if not rlist:
                    if not self.raise_on_deadline and time.perf_counter() > deadline:
                        return None
                    continue
            chunk = self.sock.recv(max(self.min_read, n - len(buf)))
            if not chunk:
                return None
            buf.extend(chunk)
            if self.reset_deadline_on_progress:
                deadline = time.perf_counter() + self.deadline_s
        out = bytearray(buf[:n]) if as_bytearray else bytes(buf[:n])
        del buf[:n]
        return out


def read_client_frame(
    reader: BufferedWsReader,
    *,
    max_len: int,
    check_mask_first: bool,
    inplace_binary: Optional[Callable[[bool, int], bool]] = None,
) -> Optional[Tuple[bool, int, Payload]]:
    """
    Reads and unmasks one client-to-server frame: `(fin, opcode, payload)`, or None when the session
    must close (EOF, unmasked frame, frame longer than `max_len`).

    A socket.timeout while waiting for the 2-byte header (between frames) propagates, so the caller can
    run its idle/heartbeat policy; one inside a frame becomes WsMidFrameTimeout. check_mask_first rejects
    an unmasked frame before its extended length is read. When `inplace_binary(fin, opcode)` holds, a
    non-empty payload is unmasked in place and returned as a uint8 ndarray aliasing the read buffer.
    """
    hdr = reader.recv_exact(2)
    if not hdr:
        return None
    try:
        return _read_frame_rest(reader, hdr, max_len, check_mask_first, inplace_binary)
    except socket.timeout as exc:
        raise WsMidFrameTimeout(str(exc)) from exc


def _read_frame_rest(
    reader: BufferedWsReader,
    hdr: bytes,
    max_len: int,
    check_mask_first: bool,
    inplace_binary: Optional[Callable[[bool, int], bool]],
) -> Optional[Tuple[bool, int, Payload]]:
    fin = bool(hdr[0] & 0x80)
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    if check_mask_first and not masked:
        return None  # RFC 6455 5.1: every client-to-server frame is masked
    length = hdr[1] & 0x7F
    if length == 126:
        ext = reader.recv_exact(2)
        if not ext:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = reader.recv_exact(8)
        if not ext:
            return None
        length = struct.unpack("!Q", ext)[0]
    if length > max_len or not masked:
        return None
    mask_key = reader.recv_exact(4)
    if not mask_key:
        return None
    if length == 0:
        return fin, opcode, b""
    fast = bool(inplace_binary is not None and inplace_binary(fin, opcode))
    payload = reader.recv_exact(length, as_bytearray=fast)
    if payload is None:
        return None
    if fast:
        return fin, opcode, unmask_inplace(payload, mask_key)  # type: ignore[arg-type]
    return fin, opcode, unmask(payload, mask_key)


__all__ = [
    "WS_GUID",
    "LOOPBACK_ADDRS",
    "MAX_HEADER_BYTES",
    "HANDSHAKE_TIMEOUT_S",
    "HEAD_DEADLINE_S",
    "OP_CONT",
    "OP_TEXT",
    "OP_BINARY",
    "OP_CLOSE",
    "OP_PING",
    "OP_PONG",
    "HEAD_OK",
    "HEAD_EMPTY",
    "HEAD_PARTIAL_EOF",
    "HEAD_TIMEOUT",
    "HEAD_TOO_LARGE",
    "LAN_SERVER_PORTS",
    "fallback_ports",
    "run_accept_loop",
    "sniff_tls",
    "read_request_head",
    "HttpRequest",
    "parse_request_head",
    "token_matches",
    "http_response",
    "https_redirect",
    "AuthFailureLimiter",
    "ws_accept",
    "ws_switching_protocols",
    "encode_frame",
    "close_payload",
    "unmask",
    "unmask_inplace",
    "pong_payload",
    "FrameHeader",
    "parse_frame_header",
    "WsProtocolError",
    "MessageAssembler",
    "WsOutbox",
    "WsMidFrameTimeout",
    "BufferedWsReader",
    "read_client_frame",
]
