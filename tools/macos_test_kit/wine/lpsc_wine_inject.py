"""
TEST 2 (inside Wine): the ORIGINAL Windows injection, unchanged.

Runs with a Windows Python (embeddable zip) through the SAME wine binary and WINEPREFIX as the game.
It imports the repository's real sensor/kinect_emulator.py (no rewrite) and lets it do exactly what it
does on Windows: find "Legacy Lab.exe", OpenProcess, VirtualAllocEx(PAGE_READWRITE), WriteProcessMemory,
CreateRemoteThread(LoadLibraryW) for tools/Legacy20_x64.dll, then hot-patch the Kinect20.dll IAT /
delay-import IAT entry of GetDefaultKinectSensor in RAM. In --mode ds4 it loads tools/LegacyMove_x64.dll.

Usage (macOS Terminal, see README):
    "$WINE" "<win python>\\python.exe" lpsc_wine_inject.py --list
    "$WINE" "<win python>\\python.exe" lpsc_wine_inject.py --mode kinect --seconds 0

Everything printed is also appended to tools/macos_test_kit/results/wine_inject_log.txt.
Standard library only.
"""
from __future__ import annotations

import argparse
import ctypes
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from lpsc_kit_common import KIT_DIR, REPO_ROOT, load_repo_module  # noqa: E402

RESULTS = KIT_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG_PATH = RESULTS / "wine_inject_log.txt"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wine_info() -> str:
    """Wine exposes wine_get_version / wine_get_host_version in ntdll; real Windows does not."""
    try:
        ntdll = ctypes.WinDLL("ntdll")
    except Exception as exc:
        return f"ntdll not loadable: {exc}"
    parts = []
    try:
        fn = ntdll.wine_get_version
        fn.restype = ctypes.c_char_p
        parts.append(f"wine={fn().decode(errors='replace')}")
    except AttributeError:
        return "NOT running under Wine (no ntdll.wine_get_version)"
    try:
        host = ntdll.wine_get_host_version
        sysname, release = ctypes.c_char_p(), ctypes.c_char_p()
        host.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
        host(ctypes.byref(sysname), ctypes.byref(release))
        parts.append(f"host={sysname.value.decode()} {release.value.decode()}")
    except Exception:
        pass
    return " ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Original Windows DLL injection, run inside the game's Wine")
    ap.add_argument("--mode", choices=["kinect", "ds4"], default="kinect",
                    help="kinect: Legacy20*.dll (camera/webcam); ds4: LegacyMove*.dll (PS Move)")
    ap.add_argument("--list", action="store_true", help="only list processes and the ones that match the game")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = until Ctrl+C)")
    args = ap.parse_args()

    log("=" * 70)
    log(f"python {sys.version.split()[0]} {platform.architecture()[0]} | {wine_info()}")
    log(f"repo={REPO_ROOT}")
    for dll in ("Legacy20.dll", "Legacy20_x64.dll", "LegacyMove.dll", "LegacyMove_x64.dll"):
        p = REPO_ROOT / "tools" / dll
        log(f"  tools/{dll}: {'found' if p.exists() else 'MISSING'}")

    ke = load_repo_module("sensor.kinect_emulator")
    cfg = {"emulate_kinect_enabled": True, "camera_mode": "ds4" if args.mode == "ds4" else "webcam"}
    emu = ke.get_kinect_emulator(cfg)

    if args.list:
        names = emu._snapshot_process_names() or {}
        log(f"{len(names)} processes visible to this Wine session:")
        for pid, name in sorted(names.items()):
            mark = "  <== GAME" if emu.is_target_process_name(name) else ""
            log(f"  pid={pid:<6} {name}{mark}")
        for m in emu._scan_for_game_processes():
            log(f"game match: {m} | 32-bit={emu._is_target_32bit(m['pid'])} | path={emu._get_process_path(m['pid'])}")
        return 0

    def on_status(connected: bool, game: str, pid: int) -> None:
        log(f"STATUS CALLBACK: connected={connected} game={game!r} pid={pid}")

    emu.register_status_callback(on_status)
    emu.start()
    log(f"emulator started (mode={args.mode}); waiting for the game... (Ctrl+C to stop)")
    t0 = time.time()
    last = None
    try:
        while args.seconds <= 0 or time.time() - t0 < args.seconds:
            st = emu.get_status()
            snap = (st["connected"], st["pid"], st["mode"], st["kinect_hooked"], st["psmove_hooked"],
                    st["last_error_code"], st["last_error_message"])
            if snap != last:
                log(f"status: {st}")
                last = snap
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        log(f"final status: {emu.get_status()}")
        emu.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
