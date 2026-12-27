"""
TEST 3 (inside Wine): carries the channels from the native macOS app to the Windows names the DLLs open.

The DLLs (tools/Legacy20*.dll, tools/LegacyMove*.dll) call OpenFileMappingW(L"Local\\...") inside Wine.
A native macOS process cannot create those Wine objects, so this helper creates them, in one of two ways:

  filemap  Zero-copy. Creates each named mapping ON A REAL FILE (CreateFileW + CreateFileMappingW(hFile,
           ..., L"Local\\...")). The macOS app mmap()s the same files (MAP_SHARED). Works only if Wine's
           file-backed mapping and the macOS mmap see the same pages in real time: that is what to test.
  relay    Copy. Creates ordinary named mappings and receives every update from the macOS app over TCP
           (127.0.0.1), writing it with the same seqlock the app uses. PS Move feedback (bytes 64..127,
           written by the game) is sent back. Slightly more CPU, but does not depend on page sharing.
  probe    Opens the channels exactly like the DLLs (OpenFileMappingW, read-only) and reports what the game
           would see: magic, version, updates per second, torn reads, latency of the 25-joint channel.

Standard library only (runs on the embeddable Windows Python). Results go to tools/macos_test_kit/results/.
"""
from __future__ import annotations

import argparse
import ctypes
import socket
import struct
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from lpsc_kit_common import (  # noqa: E402
    CHANNEL_BY_ID, CHANNELS, KIT_DIR, MAGICS, PSM_FEEDBACK_OFFSET, RELAY_PORT, SEQ_OFFSET,
    channel_name, describe_header, file_name_for,
)

RESULTS = KIT_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
FILE_SHARE_READ, FILE_SHARE_WRITE = 0x1, 0x2
OPEN_ALWAYS = 4
FILE_ATTRIBUTE_NORMAL = 0x80
PAGE_READWRITE = 0x04
FILE_MAP_READ, FILE_MAP_ALL_ACCESS = 0x0004, 0x000F001F
ERROR_ALREADY_EXISTS = 183
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k32.CreateFileW.restype = wintypes.HANDLE
k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.DWORD, wintypes.LPCWSTR]
k32.CreateFileMappingW.restype = wintypes.HANDLE
k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
k32.OpenFileMappingW.restype = wintypes.HANDLE
k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
k32.CloseHandle.argtypes = [wintypes.HANDLE]

LOG_FILE = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class View:
    """A mapped view of one channel (address + size), read/written with ctypes."""

    def __init__(self, cid: int, handle, addr: int, size: int):
        self.cid, self.handle, self.addr, self.size = cid, handle, addr, size
        self.name = CHANNEL_BY_ID[cid][1]

    def read(self, offset: int = 0, length: int = -1) -> bytes:
        n = self.size - offset if length < 0 else length
        return ctypes.string_at(self.addr + offset, n)

    def write(self, offset: int, data: bytes) -> None:
        ctypes.memmove(self.addr + offset, data, len(data))

    def seq(self, offset: int = SEQ_OFFSET) -> int:
        return struct.unpack("<I", ctypes.string_at(self.addr + offset, 4))[0]

    def set_seq(self, value: int, offset: int = SEQ_OFFSET) -> None:
        ctypes.memmove(self.addr + offset, struct.pack("<I", value & 0xFFFFFFFF), 4)


def create_named(cid: int, file_dir: Path | None) -> View:
    _, name, size, _ = CHANNEL_BY_ID[cid]
    hfile = INVALID_HANDLE_VALUE
    if file_dir is not None:
        path = file_dir / file_name_for(name)
        hfile = k32.CreateFileW(str(path), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                None, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, None)
        if not hfile or hfile == INVALID_HANDLE_VALUE:
            raise OSError(f"CreateFileW({path}) failed: {ctypes.get_last_error()}")
        k32.SetFilePointerEx(hfile, size, None, 0)
        k32.SetEndOfFile(hfile)
    hmap = k32.CreateFileMappingW(hfile, None, PAGE_READWRITE, 0, size, channel_name(name))
    err = ctypes.get_last_error()
    if not hmap:
        raise OSError(f"CreateFileMappingW({channel_name(name)}) failed: {err}")
    if err == ERROR_ALREADY_EXISTS:
        log(f"  WARNING {channel_name(name)} already existed (another process created it first)")
    addr = k32.MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, size)
    if not addr:
        raise OSError(f"MapViewOfFile({channel_name(name)}) failed: {ctypes.get_last_error()}")
    return View(cid, hmap, addr, size)


def open_named_readonly(cid: int) -> View | None:
    """Exactly what the DLLs do: OpenFileMappingW on the Local\\ name (never creates it)."""
    _, name, size, _ = CHANNEL_BY_ID[cid]
    hmap = k32.OpenFileMappingW(FILE_MAP_READ, False, channel_name(name))
    if not hmap:
        return None
    addr = k32.MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, size)
    return View(cid, hmap, addr, size) if addr else None


def latency_ms(view: View) -> float | None:
    """Age of the last 25-joint frame: timestamp_ms (uint64 at offset 16) vs this process's clock."""
    if view.cid != 1:
        return None
    ts = struct.unpack("<Q", view.read(16, 8))[0]
    return (time.time() * 1000.0 - ts) if ts else None


# ----------------------------------------------------------------------------------------- filemap
def run_filemap(args) -> int:
    file_dir = Path(args.dir)
    file_dir.mkdir(parents=True, exist_ok=True)
    log(f"filemap: creating file-backed named mappings in {file_dir}")
    views = [create_named(c[0], file_dir) for c in CHANNELS]
    for v in views:
        log(f"  {channel_name(v.name)} -> {file_dir / file_name_for(v.name)} ({v.size} B)")
    log("Keep this window open. Start the macOS side with: python3 lpsc_mac_ipc.py selftest --mode filemap")
    return monitor(views, args.seconds)


# ------------------------------------------------------------------------------------------- relay
def run_relay(args) -> int:
    views = {c[0]: create_named(c[0], None) for c in CHANNELS}
    seqs = {cid: (v.seq() + 2) & ~1 for cid, v in views.items()}
    log(f"relay: named mappings created; listening on 127.0.0.1:{args.port}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    stats = {"msgs": 0, "bytes": 0}

    def recv_exact(conn, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return bytes(buf)

    def serve(conn) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        last_fb = {}
        stop_ev = threading.Event()

        def feedback_loop():
            # PS Move: the game writes bytes 64..127 (its own seq at 64); send them back when they change
            while not stop_ev.is_set():
                for cid in (7, 8, 9, 10):
                    if stop_ev.is_set():
                        return
                    v = views[cid]
                    s1 = v.seq(PSM_FEEDBACK_OFFSET)
                    if s1 & 1 or last_fb.get(cid) == s1:
                        continue
                    data = v.read(PSM_FEEDBACK_OFFSET, 64)
                    if v.seq(PSM_FEEDBACK_OFFSET) != s1:
                        continue
                    last_fb[cid] = s1
                    try:
                        conn.sendall(struct.pack("<4sBII", b"LPSF", cid, PSM_FEEDBACK_OFFSET, 64) + data)
                    except OSError:
                        return
                stop_ev.wait(0.005)

        fb_thread = threading.Thread(target=feedback_loop, daemon=True)
        fb_thread.start()
        try:
            while True:
                magic, cid, offset, length = struct.unpack("<4sBII", recv_exact(conn, 13))
                payload = recv_exact(conn, length)
                if magic != b"LPSR" or cid not in views or offset != 0 or length > views[cid].size:
                    log(f"  bad message ignored: {magic!r} cid={cid} off={offset} len={length}")
                    continue
                v = views[cid]
                # Same seqlock as the app: odd while writing, even when consistent
                seqs[cid] = (seqs[cid] + 1) | 1
                v.set_seq(seqs[cid])
                v.write(0, payload[:SEQ_OFFSET])
                if length > SEQ_OFFSET + 4:
                    v.write(SEQ_OFFSET + 4, payload[SEQ_OFFSET + 4:])
                seqs[cid] += 1
                v.set_seq(seqs[cid])
                stats["msgs"] += 1
                stats["bytes"] += length
        finally:
            stop_ev.set()
            fb_thread.join(timeout=0.2)

    def accept_loop():
        while True:
            conn, addr = srv.accept()
            log(f"  macOS side connected from {addr}")
            try:
                serve(conn)
            except (ConnectionError, OSError) as exc:
                log(f"  macOS side disconnected ({exc})")
            finally:
                conn.close()

    threading.Thread(target=accept_loop, daemon=True).start()
    log("Keep this window open. Start the macOS side with: python3 lpsc_mac_ipc.py selftest --mode relay")
    t_last, m_last, b_last = time.time(), 0, 0
    t0 = time.time()
    try:
        while args.seconds <= 0 or time.time() - t0 < args.seconds:
            time.sleep(2.0)
            now = time.time()
            dt = now - t_last
            log(f"  relay: {(stats['msgs'] - m_last) / dt:.0f} msg/s, {(stats['bytes'] - b_last) / dt / 1e6:.1f} MB/s")
            t_last, m_last, b_last = now, stats["msgs"], stats["bytes"]
    except KeyboardInterrupt:
        pass
    return 0


# ------------------------------------------------------------------------------------------- probe
def monitor(views, seconds: float, readonly_label: str = "") -> int:
    last_seq = {v.cid: v.seq() for v in views}
    changes = {v.cid: 0 for v in views}
    torn = {v.cid: 0 for v in views}
    t0 = t_report = time.time()
    try:
        while seconds <= 0 or time.time() - t0 < seconds:
            for v in views:
                s1 = v.seq()
                if s1 & 1:
                    continue
                v.read(0, 64)
                s2 = v.seq()
                if s1 != s2:
                    torn[v.cid] += 1
                    continue
                if s1 != last_seq[v.cid]:
                    changes[v.cid] += 1
                    last_seq[v.cid] = s1
            time.sleep(0.002)
            if time.time() - t_report >= 2.0:
                dt = time.time() - t_report
                t_report = time.time()
                log(f"--- {readonly_label}what the game sees ---")
                for v in views:
                    lat = latency_ms(v)
                    lat_s = f" latency={lat:.1f}ms" if lat is not None else ""
                    log(f"  {channel_name(v.name):<44} {describe_header(v.read(0, 12)):<24} "
                        f"{changes[v.cid] / dt:6.1f} upd/s torn={torn[v.cid]}{lat_s}")
                    changes[v.cid] = torn[v.cid] = 0
    except KeyboardInterrupt:
        pass
    return 0


def run_probe(args) -> int:
    views = []
    for c in CHANNELS:
        v = open_named_readonly(c[0])
        log(f"  OpenFileMappingW({channel_name(c[1])}): {'OK' if v else 'NOT FOUND'}")
        if v:
            views.append(v)
    if not views:
        log("No channel exists. Start 'filemap' or 'relay' first (or the macOS side).")
        return 1
    return monitor(views, args.seconds, "probe: ")


def main() -> int:
    global LOG_FILE
    ap = argparse.ArgumentParser(description="Wine-side channel bridge for the macOS test kit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_fm = sub.add_parser("filemap")
    p_fm.add_argument("--dir", required=True, help=r"Windows path of the shared folder, e.g. Z:\Users\me\lpsc_ipc")
    p_fm.add_argument("--seconds", type=float, default=0.0)
    p_rl = sub.add_parser("relay")
    p_rl.add_argument("--port", type=int, default=RELAY_PORT)
    p_rl.add_argument("--seconds", type=float, default=0.0)
    p_pr = sub.add_parser("probe")
    p_pr.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    LOG_FILE = RESULTS / f"wine_bridge_{args.cmd}_log.txt"
    log("=" * 70)
    log(f"lpsc_wine_bridge {args.cmd} | python {sys.version.split()[0]} | magics known: {sorted(MAGICS.values())}")
    return {"filemap": run_filemap, "relay": run_relay, "probe": run_probe}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
