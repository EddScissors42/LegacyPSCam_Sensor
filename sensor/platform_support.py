"""
Single place for "which operating system are we on and what can it do".

Every platform decision of the app goes through this module, so a new platform (macOS today) is added by
filling in one table instead of hunting `sys.platform` checks across the code:

- IS_WINDOWS / IS_MACOS / PLATFORM_NAME
- user_data_root(): where config.json, logs, the model cache, TLS keys and updates live
- ipc_dir(): where the file-backed shared-memory channels live on platforms without named mappings
- open_in_shell(): open a folder or file in Explorer / Finder
- CAPABILITIES: which hardware/game features exist on this platform (the UI hides the rest)

Windows behaviour is the reference and stays exactly as it was: %APPDATA%\\LegacyPSCam_Sensor and named
`Local\\...` mappings. Environment overrides (`LEGACYPSCAM_DATA_DIR`, `LEGACYPSCAM_IPC_DIR`) exist for tests
and for development machines.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Union

APP_DIR_NAME = "LegacyPSCam_Sensor"
DATA_DIR_ENV = "LEGACYPSCAM_DATA_DIR"
IPC_DIR_ENV = "LEGACYPSCAM_IPC_DIR"

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
PLATFORM_NAME = "windows" if IS_WINDOWS else ("macos" if IS_MACOS else ("linux" if IS_LINUX else sys.platform))


@dataclass(frozen=True)
class PlatformCapabilities:
    """What this platform can run. False means the feature is hidden or reports itself as unavailable."""

    game_hook: bool          # Kinect20/PS Move DLL injection into Just Dance (Windows only today)
    named_shared_memory: bool  # mmap(..., tagname="Local\\...") (Windows); otherwise file-backed channels
    ps4_camera: bool         # PS4 Camera native WinUSB backend
    ds4_hid: bool            # DualShock 4 through Windows HID
    framebus: bool           # PSCam4Win FrameBus reader
    gesture_input: bool      # SendInput ENTER for the arm-raise gesture
    webcam: bool             # OpenCV webcam capture
    phone: bool              # Phone Camera / Phone Controller servers (pure Python)
    system_tray: bool        # Qt system tray (Background Mode)
    opencv_window_thread: bool  # cv2.imshow from the tracking thread (macOS only allows UI on the main thread)


if IS_WINDOWS:
    CAPABILITIES = PlatformCapabilities(
        game_hook=True, named_shared_memory=True, ps4_camera=True, ds4_hid=True, framebus=True,
        gesture_input=True, webcam=True, phone=True, system_tray=True, opencv_window_thread=True,
    )
elif IS_MACOS:
    # The game runs inside Wine on macOS; the bridge to it is still being tested (tools/macos_test_kit).
    CAPABILITIES = PlatformCapabilities(
        game_hook=False, named_shared_memory=False, ps4_camera=False, ds4_hid=False, framebus=False,
        gesture_input=False, webcam=True, phone=True, system_tray=True, opencv_window_thread=False,
    )
else:
    CAPABILITIES = PlatformCapabilities(
        game_hook=False, named_shared_memory=False, ps4_camera=False, ds4_hid=False, framebus=False,
        gesture_input=False, webcam=True, phone=True, system_tray=True, opencv_window_thread=True,
    )


def default_data_root() -> Path:
    """The platform's standard per-user application data folder (before overrides)."""
    if IS_WINDOWS:
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / APP_DIR_NAME
    if IS_MACOS:
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    return Path.home() / ".config" / APP_DIR_NAME


def user_data_root() -> Path:
    """
    Where config.json, logs, the model cache, TLS keys and staged updates are stored (not created here).

    Order: LEGACYPSCAM_DATA_DIR, then an explicit APPDATA (Windows always has one; the test suites set it on
    every platform to isolate the run), then the platform default.
    """
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / APP_DIR_NAME
    return default_data_root()


def ipc_dir() -> Path:
    """Folder of the file-backed shared-memory channels (platforms without named mappings). Created on use."""
    override = os.environ.get(IPC_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return user_data_root() / "ipc"


def open_in_shell(target: Union[str, Path]) -> bool:
    """Opens a folder or file with the system shell (Explorer, Finder, xdg-open). Returns False on failure."""
    path = str(target)
    try:
        if IS_WINDOWS:
            os.startfile(path)  # type: ignore[attr-defined]  # noqa: S606 - Windows shell open
        elif IS_MACOS:
            subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


__all__ = [
    "APP_DIR_NAME",
    "CAPABILITIES",
    "DATA_DIR_ENV",
    "IPC_DIR_ENV",
    "IS_LINUX",
    "IS_MACOS",
    "IS_WINDOWS",
    "PLATFORM_NAME",
    "PlatformCapabilities",
    "default_data_root",
    "ipc_dir",
    "open_in_shell",
    "user_data_root",
]
