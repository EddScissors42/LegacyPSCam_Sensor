"""
Single-instance guard: two copies of Legacy PSCam Sensor are explicitly forbidden.

Two copies would fight over the cameras (the PS4 Camera's WinUSB handle and webcams are exclusive), the
DualShock 4 HID handle, the phone server ports, and the shared-memory channels the game reads; both would
also try to hook Just Dance. So the first copy holds a named Windows mutex for its whole life, and any
later copy refuses to start: it tells the user, asks the running copy to show its window (it may be
hidden in the tray), and exits.

On macOS / Linux the lock is an exclusive `flock` on a file in the app data folder: the system drops it
when the process ends, so a crash never locks the user out. Bringing the open copy to the front is
Windows-only for now.

Under `LEGACYPSCAM_IPC_NAMESPACE` (the test suite) the names get the test suffix, so tests never collide
with a copy the user has open.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

from sensor.ipc_names import ipc_name

MUTEX_NAME = "Local\\LegacyPSCamSensor.SingleInstance"
ACTIVATE_EVENT_NAME = "Local\\LegacyPSCamSensor.Activate"

ERROR_ALREADY_EXISTS = 183
WAIT_OBJECT_0 = 0
EVENT_MODIFY_STATE = 0x0002
SYNCHRONIZE = 0x00100000

ALREADY_RUNNING_TITLE = "Legacy PSCam Sensor"
ALREADY_RUNNING_MESSAGE = (
    "Legacy PSCam Sensor is already running.\n\n"
    "Only one copy can run at a time: two copies would fight over the camera, the controller "
    "and the connection to Just Dance.\n\n"
    "The open copy will be brought to the front (look for its icon in the system tray)."
)

_lock = threading.Lock()
_mutex_handle = None
_event_handle = None
_listener: Optional[threading.Thread] = None
_listener_stop = threading.Event()
_posix_lock_file = None


def _posix_lock_path():
    from sensor.platform_support import user_data_root

    safe = ipc_name(MUTEX_NAME).replace("Local\\", "").replace("\\", "_")
    return user_data_root() / f"{safe}.lock"


def _acquire_posix_lock(wait_s: float) -> bool:
    global _posix_lock_file
    if _posix_lock_file is not None:
        return True
    try:
        import fcntl

        path = _posix_lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a+")
    except Exception:
        return True  # no lock possible: do not lock the user out
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while True:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            _posix_lock_file = f
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                f.close()
                return False
            time.sleep(0.25)
        except Exception:
            f.close()
            return True


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateMutexW.restype = wintypes.HANDLE
    k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k32.CreateEventW.restype = wintypes.HANDLE
    k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenEventW.restype = wintypes.HANDLE
    k32.SetEvent.argtypes = [wintypes.HANDLE]
    k32.SetEvent.restype = wintypes.BOOL
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return ctypes, k32


def acquire_single_instance(wait_s: float = 3.0) -> bool:
    """
    Takes the instance lock for this process. Returns False when another copy holds it.

    `wait_s` covers a restart (the auto-updater relaunch, or reopening right after Quit): the old
    copy may still be shutting down for a moment, so the lock is retried for that long.
    """
    global _mutex_handle, _event_handle
    if sys.platform != "win32":
        with _lock:
            return _acquire_posix_lock(wait_s)
    with _lock:
        if _mutex_handle is not None:
            return True
        try:
            ctypes, k32 = _kernel32()
        except Exception:
            return True  # no Win32 API: nothing to guard against
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            handle = k32.CreateMutexW(None, False, ipc_name(MUTEX_NAME))
            # Access denied: it exists, made by a copy running as administrator
            already = ctypes.get_last_error() in (ERROR_ALREADY_EXISTS, 5 if not handle else ERROR_ALREADY_EXISTS)
            if handle and not already:
                _mutex_handle = handle
                # Auto-reset event the next copy signals to bring this one to the front
                _event_handle = k32.CreateEventW(None, False, False, ipc_name(ACTIVATE_EVENT_NAME)) or None
                return True
            if handle:
                k32.CloseHandle(handle)
            if not handle and not already:
                return True  # the mutex could not be created at all: do not lock the user out
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)


def release_single_instance() -> None:
    """Gives the lock back (normally the process exit does this)."""
    global _mutex_handle, _event_handle, _listener, _posix_lock_file
    _listener_stop.set()
    with _lock:
        if sys.platform != "win32":
            if _posix_lock_file is not None:
                try:
                    _posix_lock_file.close()  # closing the descriptor releases the flock
                except Exception:
                    pass
                _posix_lock_file = None
            return
        try:
            _, k32 = _kernel32()
        except Exception:
            return
        for h in (_event_handle, _mutex_handle):
            if h:
                try:
                    k32.CloseHandle(h)
                except Exception:
                    pass
        _event_handle = None
        _mutex_handle = None
        _listener = None


def signal_running_instance() -> bool:
    """Asks the copy that holds the lock to show its window. Returns True if it was reached."""
    if sys.platform != "win32":
        return False
    try:
        _, k32 = _kernel32()
        handle = k32.OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, False, ipc_name(ACTIVATE_EVENT_NAME))
        if not handle:
            return False
        try:
            return bool(k32.SetEvent(handle))
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return False


def start_activation_listener(on_activate: Callable[[], None]) -> bool:
    """
    Calls `on_activate` (on a daemon thread) whenever another copy was refused and asked this one to
    come to the front. The callback must hand off to the UI thread itself (e.g. by emitting a Qt signal).
    """
    global _listener
    if sys.platform != "win32" or _event_handle is None:
        return False
    if _listener is not None and _listener.is_alive():
        return True
    _listener_stop.clear()
    event_handle = _event_handle

    def _loop():
        try:
            _, k32 = _kernel32()
        except Exception:
            return
        while not _listener_stop.is_set():
            if k32.WaitForSingleObject(event_handle, 500) == WAIT_OBJECT_0 and not _listener_stop.is_set():
                try:
                    on_activate()
                except Exception:
                    pass

    _listener = threading.Thread(target=_loop, name="SingleInstanceActivation", daemon=True)
    _listener.start()
    return True


def show_already_running_message() -> None:
    """Native message box (shown before Qt starts, so it needs no QApplication)."""
    print(f"[ERROR] {ALREADY_RUNNING_MESSAGE.splitlines()[0]}")
    if sys.platform != "win32":
        return
    try:
        import ctypes

        MB_OK, MB_ICONWARNING, MB_SETFOREGROUND, MB_TOPMOST = 0x0, 0x30, 0x10000, 0x40000
        ctypes.windll.user32.MessageBoxW(
            None, ALREADY_RUNNING_MESSAGE, ALREADY_RUNNING_TITLE, MB_OK | MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST
        )
    except Exception:
        pass


def enforce_single_instance(wait_s: float = 3.0, show_message: bool = True) -> bool:
    """
    The startup gate: True if this process may run. Otherwise the user is told, the running copy
    is brought to the front, and the caller must exit.
    """
    if acquire_single_instance(wait_s=wait_s):
        return True
    if show_message:
        show_already_running_message()
    signal_running_instance()
    return False
