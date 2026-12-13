"""
Windows Win32 Gesture Action & Foreground Process Helpers for Legacy PSCam Sensor.

Extracted from `skalitz.vision.gesture_detector` so the Skalitz Tracking Engine remains
100% OS-agnostic (zero `ctypes.windll` inside `skalitz/`).
"""
from __future__ import annotations

import ctypes
import os
import threading
import time

LEGACY_LAB_PROCESS_NAMES = frozenset({
    "legacy lab.exe",
    "legacylab.exe",
    "legacylab_offline.exe",
    "legacy lab offline.exe",
    "legacylaboffline.exe",
})

LEGACY_2018_PROCESS_NAMES = frozenset({
    "legacy.exe",
    "justdance.exe",
    "justdance2017.exe",
    "justdance2018.exe",
    "jdlegacy.exe",
})


def get_foreground_process_name() -> str:
    """Fast (< 0.1 ms) Win32 lookup of the lowercase executable filename owning the foreground window."""
    if os.name != "nt":
        return ""
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not h_proc:
            return ""
        try:
            buf_len = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
                return os.path.basename(buf.value).strip().lower()
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return ""
    return ""


def is_legacy_2018_foreground() -> bool:
    """Returns True ONLY when a Just Dance Legacy 2018 game window is currently focused."""
    exe = get_foreground_process_name()
    return bool(exe and exe in LEGACY_2018_PROCESS_NAMES)


def is_just_dance_foreground() -> bool:
    """Returns True when either Just Dance Legacy Lab or Legacy 2018 is currently focused."""
    exe = get_foreground_process_name()
    return bool(exe and (exe in LEGACY_LAB_PROCESS_NAMES or exe in LEGACY_2018_PROCESS_NAMES))


if os.name == "nt":
    from ctypes import wintypes as _wintypes

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", _wintypes.DWORD),
            ("cntUsage", _wintypes.DWORD),
            ("th32ProcessID", _wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", _wintypes.DWORD),
            ("cntThreads", _wintypes.DWORD),
            ("th32ParentProcessID", _wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", _wintypes.DWORD),
            ("szExeFile", _wintypes.WCHAR * 260),
        ]
else:
    _PROCESSENTRY32W = None


def is_legacy_lab_running() -> bool:
    """Fast (< 1 ms) Win32 Toolhelp32 exact-name check for whether Just Dance Legacy Lab is running."""
    if os.name != "nt" or _PROCESSENTRY32W is None:
        return False
    try:
        TH32CS_SNAPPROCESS = 0x00000002
        k32 = ctypes.windll.kernel32
        h_snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        invalid = ctypes.c_void_p(-1).value
        if not h_snap or h_snap == -1 or h_snap == invalid:
            return False
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        try:
            if k32.Process32FirstW(h_snap, ctypes.byref(pe)):
                while True:
                    exe_name = pe.szExeFile.strip().lower()
                    if exe_name in LEGACY_LAB_PROCESS_NAMES:
                        return True
                    if not k32.Process32NextW(h_snap, ctypes.byref(pe)):
                        break
        finally:
            k32.CloseHandle(h_snap)
    except Exception:
        return False
    return False


# Whitelisted navigation keys for Phone Controller D-Pad + Legacy Lab action keycaps:
# name -> (vk_code, hardware_scan_code, is_extended_key)
_NAV_KEY_MAP = {
    "up": (0x26, 0x48, True),
    "down": (0x28, 0x50, True),
    "left": (0x25, 0x4B, True),
    "right": (0x27, 0x4D, True),
    "enter": (0x0D, 0x1C, False),
    "backspace": (0x08, 0x0E, False),
    "shift": (0xA0, 0x2A, False),
}


def dispatch_keystroke(
    key_name: str,
    require_game_focus: bool = True,
    dry_run: bool = False,
) -> bool:
    """
    Dispatches a whitelisted navigation keystroke (`up`, `down`, `left`, `right`,
    `enter`, `backspace`, `shift`) via Win32 `keybd_event` with hardware scan codes.
    When `require_game_focus=True` (default), silently ignores calls unless a Just Dance
    PC window is currently focused.
    """
    spec = _NAV_KEY_MAP.get(str(key_name or "").strip().lower())
    if spec is None:
        return False
    if dry_run or os.name != "nt":
        return True
    if require_game_focus and not is_just_dance_foreground():
        return False

    vk_code, scan_code, is_ext = spec

    def _worker():
        try:
            KEYEVENTF_EXTENDEDKEY = 0x0001
            KEYEVENTF_KEYUP = 0x0002
            down_flags = KEYEVENTF_EXTENDEDKEY if is_ext else 0
            up_flags = KEYEVENTF_KEYUP | down_flags
            ctypes.windll.user32.keybd_event(vk_code, scan_code, down_flags, 0)
            time.sleep(0.03)
            ctypes.windll.user32.keybd_event(vk_code, scan_code, up_flags, 0)
        except Exception as e:
            print(f"[WARN] Failed to dispatch key '{key_name}': {e}")

    threading.Thread(target=_worker, daemon=True, name=f"NavKey-{key_name}").start()
    return True


def dispatch_enter_keystroke(dry_run: bool = False) -> None:
    """Simulates a physical Enter key press via Windows keybd_event in a non-blocking thread."""
    if dry_run or os.name != "nt":
        return

    def _worker():
        try:
            VK_RETURN = 0x0D
            SCAN_RETURN = 0x1C
            KEYEVENTF_KEYUP = 0x0002
            ctypes.windll.user32.keybd_event(VK_RETURN, SCAN_RETURN, 0, 0)
            time.sleep(0.04)
            ctypes.windll.user32.keybd_event(VK_RETURN, SCAN_RETURN, KEYEVENTF_KEYUP, 0)
            print("[GESTURE] Virtual ENTER keystroke dispatched to active window.")
        except Exception as e:
            print(f"[WARN] Failed to dispatch Enter key: {e}")

    threading.Thread(target=_worker, daemon=True, name="GestureEnterKeyThread").start()


__all__ = [
    "LEGACY_LAB_PROCESS_NAMES",
    "LEGACY_2018_PROCESS_NAMES",
    "get_foreground_process_name",
    "is_legacy_2018_foreground",
    "is_just_dance_foreground",
    "is_legacy_lab_running",
    "dispatch_keystroke",
    "dispatch_enter_keystroke",
]
