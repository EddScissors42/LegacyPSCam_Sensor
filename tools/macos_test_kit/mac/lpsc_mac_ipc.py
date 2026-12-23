"""
macOS side of the channel bridge (TEST 3), plus a self-test that needs only the standard library.

On Windows the app opens each channel with mmap.mmap(-1, size, tagname="Local\\..."). macOS Python has no
`tagname`, and a native macOS process cannot reach Wine's named objects anyway. MacTransport replaces
those mmaps with one of the two transports of wine/lpsc_wine_bridge.py:

  filemap  mmap(MAP_SHARED) of the same files the Wine helper mapped with CreateFileMappingW (zero copy)
  relay    a local buffer per channel; every consistent update (even seq) is sent over TCP to the Wine
           relay, and PS Move feedback (bytes 64..127) comes back into the buffer

Use from the other scripts:
    transport = MacTransport("relay");  transport.install_into(module)  # before the module creates mmaps

Self-test (writes a fake JDB2/JMI1 header stream; check it with `lpsc_wine_bridge.py probe` in Wine):
    python3 lpsc_mac_ipc.py selftest --mode filemap --dir ~/lpsc_ipc --seconds 30
    python3 lpsc_mac_ipc.py selftest --mode relay --seconds 30
"""
from __future__ import annotations

import argparse
import mmap as _real_mmap
import os
import platform
import socket
import struct
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from lpsc_kit_common import (  # noqa: E402
    CHANNELS, KIT_DIR, PSM_FEEDBACK_OFFSET, RELAY_PORT, SEQ_OFFSET, channel_name, file_name_for,
)

RESULTS = KIT_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def _channel_for_tagname(tagname: str):
    for c in CHANNELS:
        if tagname in (c[1], channel_name(c[1])):
            return c
    return None


class MacTransport:
    def __init__(self, mode: str, file_dir: str | None = None, host: str = "127.0.0.1", port: int = RELAY_PORT):
        if mode not in ("filemap", "relay"):
            raise ValueError("mode must be 'filemap' or 'relay'")
        self.mode = mode
        self.file_dir = Path(os.path.expanduser(file_dir)) if file_dir else None
        if mode == "filemap" and self.file_dir is None:
            raise ValueError("filemap needs --dir (the folder the Wine helper mapped)")
        self.host, self.port = host, port
        self.buffers: dict[int, _real_mmap.mmap] = {}
        self._files = []
        self._sock = None
        self._lock = threading.Lock()
        self._last_sent: dict[int, int] = {}
        self.sent_msgs = 0
        self.sent_bytes = 0
        self.feedback_msgs = 0
        self.reconnects = 0
        self._stop = threading.Event()
        if mode == "relay":
            self._connect()
            threading.Thread(target=self._sender_loop, daemon=True, name="LpscRelaySender").start()
            threading.Thread(target=self._feedback_loop, daemon=True, name="LpscRelayFeedback").start()

    # -- channel creation ---------------------------------------------------------------------------
    def open_channel(self, tagname: str, size: int) -> _real_mmap.mmap:
        c = _channel_for_tagname(tagname)
        if c is None:
            raise ValueError(f"unknown channel {tagname!r}")
        cid, name, csize, _ = c
        if size != csize:
            print(f"[WARN] {name}: app asked {size} B, kit table says {csize} B (contract changed?)")
        with self._lock:
            if cid in self.buffers:
                return self.buffers[cid]
            if self.mode == "filemap":
                path = self.file_dir / file_name_for(name)
                if not path.exists():
                    raise FileNotFoundError(f"{path} missing: start 'lpsc_wine_bridge.py filemap' in Wine first")
                f = open(path, "r+b")
                if os.path.getsize(path) < size:
                    f.truncate(size)
                mm = _real_mmap.mmap(f.fileno(), size)  # MAP_SHARED on macOS
                self._files.append(f)
            else:
                mm = _real_mmap.mmap(-1, size)
            self.buffers[cid] = mm
            return mm

    def install_into(self, module) -> None:
        """Makes `module`'s mmap.mmap(-1, size, tagname=...) calls use this transport."""
        transport = self

        def _mmap(fileno, length, *args, tagname=None, **kwargs):
            if tagname is not None:
                return transport.open_channel(tagname, length)
            return _real_mmap.mmap(fileno, length, *args, **kwargs)

        shim = types.SimpleNamespace(**{k: getattr(_real_mmap, k) for k in dir(_real_mmap) if not k.startswith("__")})
        shim.mmap = _mmap
        module.mmap = shim
        # After v0.15.1 the app opens every channel through sensor.ipc_names.open_shared_channel(name, size);
        # the patch above still covers older checkouts that call mmap(..., tagname=) directly.
        if hasattr(module, "open_shared_channel"):
            module.open_shared_channel = lambda name, size: transport.open_channel(channel_name(name), size)

    # -- relay ----------------------------------------------------------------------------------------
    def _connect(self) -> None:
        deadline = time.time() + 15
        while True:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(None)
                self._sock = s
                print(f"[OK] connected to the Wine relay at {self.host}:{self.port}")
                return
            except OSError as exc:
                if time.time() > deadline:
                    raise ConnectionError(f"Wine relay not reachable on {self.host}:{self.port}: {exc}") from exc
                time.sleep(0.5)

    def _sender_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                items = list(self.buffers.items())
            for cid, mm in items:
                s1 = struct.unpack_from("<I", mm, SEQ_OFFSET)[0]
                if s1 & 1 or self._last_sent.get(cid) == s1:
                    continue
                if cid >= 7:
                    data = mm[0:PSM_FEEDBACK_OFFSET]   # PS Move: only the sensor -> game half
                else:
                    data = mm[:]
                if struct.unpack_from("<I", mm, SEQ_OFFSET)[0] != s1:
                    continue  # torn: the writer moved on, take the next one
                self._last_sent[cid] = s1
                try:
                    self._sock.sendall(struct.pack("<4sBII", b"LPSR", cid, 0, len(data)) + data)
                    self.sent_msgs += 1
                    self.sent_bytes += len(data)
                except OSError as exc:
                    # The Wine side went away (game or helper restarted): keep trying to come back
                    print(f"[WARN] relay send failed ({exc}); reconnecting...")
                    self.reconnects += 1
                    self._last_sent.clear()
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    while not self._stop.is_set():
                        try:
                            self._connect()
                            threading.Thread(target=self._feedback_loop, daemon=True).start()
                            break
                        except ConnectionError:
                            time.sleep(1.0)
                    break
            time.sleep(0.001)

    def _feedback_loop(self) -> None:
        sock = self._sock

        def recv_exact(n):  # bound to the socket this loop was started for (a reconnect starts a new loop)
            buf = bytearray()
            while len(buf) < n:
                chunk = sock.recv(n - len(buf))
                if not chunk:
                    raise ConnectionError("closed")
                buf += chunk
            return bytes(buf)

        try:
            while not self._stop.is_set():
                magic, cid, offset, length = struct.unpack("<4sBII", recv_exact(13))
                data = recv_exact(length)
                mm = self.buffers.get(cid)
                if magic == b"LPSF" and mm is not None and offset + length <= len(mm):
                    mm[offset:offset + length] = data
                    self.feedback_msgs += 1
        except (ConnectionError, OSError):
            pass

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        for mm in self.buffers.values():
            try:
                mm.close()
            except Exception:
                pass
        for f in self._files:
            f.close()


# ------------------------------------------------------------------------------------------ selftest
def selftest(args) -> int:
    t = MacTransport(args.mode, file_dir=args.dir, port=args.port)
    body = t.open_channel(channel_name("Local\\LegacyWebcamKinectBody25"), 4976)
    image = t.open_channel(channel_name("Local\\LegacyWebcamKinectImage"), 1305632)
    seq_b = struct.unpack_from("<I", body, SEQ_OFFSET)[0] & ~1
    seq_i = struct.unpack_from("<I", image, SEQ_OFFSET)[0] & ~1
    print(f"selftest: writing JDB2 at 60 Hz and JMI1 at 30 Hz for {args.seconds:.0f} s "
          f"(mode={args.mode}). Watch 'lpsc_wine_bridge.py probe' in Wine.")
    t0 = time.time()
    n = 0
    period = 1.0 / 60.0
    next_t = time.perf_counter()
    while time.time() - t0 < args.seconds:
        now_ms = int(time.time() * 1000)
        seq_b += 1
        struct.pack_into("<I", body, SEQ_OFFSET, seq_b)                      # odd: writing
        struct.pack_into("<IIIIQfI", body, 0, 0x3242444A, 2, seq_b, 1, now_ms, 0.9, 0)
        struct.pack_into("<ffff", body, 32, (n % 120) / 100.0, 1.0, 2.0, 1.0)  # moving SpineBase
        seq_b += 1
        struct.pack_into("<I", body, SEQ_OFFSET, seq_b)                      # even: consistent
        if n % 2 == 0:
            seq_i += 1
            struct.pack_into("<I", image, SEQ_OFFSET, seq_i)
            struct.pack_into("<IIIIIIQ", image, 0, 0x31494D4A, 1, seq_i, 1, 640, 480, now_ms)
            image[32:32 + 4096] = bytes([n & 0xFF]) * 4096
            seq_i += 1
            struct.pack_into("<I", image, SEQ_OFFSET, seq_i)
        n += 1
        next_t += period
        time.sleep(max(0.0, next_t - time.perf_counter()))
    dt = time.time() - t0
    msg = (f"selftest done: {n} body frames in {dt:.1f} s ({n / dt:.1f}/s), mode={args.mode}, "
           f"relay msgs={t.sent_msgs} bytes={t.sent_bytes}")
    print(msg)
    with open(RESULTS / "mac_selftest_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    t.close()
    return 0


def info(_args) -> int:
    lines = [
        f"python {sys.version.split()[0]} ({platform.python_implementation()})",
        f"platform {platform.platform()} machine={platform.machine()}",
        f"mac_ver {platform.mac_ver()}",
    ]
    for mod in ("numpy", "cv2", "mediapipe", "usb"):
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, '__version__', 'ok')}")
        except Exception as exc:
            lines.append(f"{mod} NOT AVAILABLE ({exc.__class__.__name__}: {exc})")
    for line in lines:
        print(line)
    with open(RESULTS / "mac_python_info.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="macOS side of the Legacy PSCam channel bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest")
    p.add_argument("--mode", choices=["filemap", "relay"], required=True)
    p.add_argument("--dir", default=None, help="filemap: the folder the Wine helper mapped (macOS path)")
    p.add_argument("--port", type=int, default=RELAY_PORT)
    p.add_argument("--seconds", type=float, default=30.0)
    sub.add_parser("info")
    args = ap.parse_args()
    return {"selftest": selftest, "info": info}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
