"""
Legacy PSCam Sensor — DualShock 4 Bluetooth HID Driver (Native Windows HID)
Enables using the Sony DualShock 4 (CUH-ZCT1 / CUH-ZCT2) as a physical hand
controller for Just Dance PC.

Features:
  1. Zero external dependencies: Uses native Windows SetupAPI & hid.dll via ctypes.
  2. Automatic Bluetooth HID device enumeration (VID 0x054C, PID 0x05C4 / 0x09CC).
  3. Extended Report 0x11 handshake: Activates 6-axis IMU (gyro + accel) and lightbar.
  4. Hardware Accelerometer scaling: Translates raw 8192 LSB/1G into calibrated G-forces.
  5. High-frequency streaming: Up to 500+ Hz polling rate with low CPU overhead.
  6. Haptic rumble feedback and customizable RGB lightbar (default: PlayStation Blue).
  7. Live battery percentage and charging state detection.
"""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import math
import os
import re
import struct
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import zlib

from sensor.psmove_shared_memory import (
    DS4_GYRO_LSB_PER_RAD_S,
    PSMOVE_ACCEL_COUNTS_PER_G,
    PSMOVE_BTN_TRIGGER,
    PSMOVE_FLAG_HIDE_DS4,
    buttons_dict_to_psmove_mask,
    compute_psmove_flick_counts,
    ds4_to_psmove_imu,
    encode_psmove_battery,
    get_psmove_bridge,
)

# Windows API constants
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
OPEN_EXISTING = 3
FILE_FLAG_OVERLAPPED = 0x40000000
ERROR_IO_PENDING = 997
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 0x00000102
HIDP_STATUS_SUCCESS = 0x00110000

DIGCF_PRESENT = 0x00000002
DIGCF_DEVICEINTERFACE = 0x00000010

# Sony Vendor and Product IDs
SONY_VID = 0x054C
DS4_PID_V1 = 0x05C4
DS4_PID_V2 = 0x09CC
DUALSENSE_PIDS = (0x0CE6, 0x0DF2)  # DualSense, DualSense Edge

# Target Vendor and Product IDs for Official Sony DS4, Licensed Third-Party & Known Clone Chips
KNOWN_DS4_TARGETS: Dict[str, Tuple[str, ...]] = {
    "054c": ("05c4", "09cc", "0ba0", "0ce6", "0df2"),  # Official Sony DS4 v1, v2, USB Wireless Adapter, DualSense
    "0f0d": ("0055", "0066", "0084", "00a0", "00ee", "011c", "00c1"),  # Hori (Onyx, Mini, Fighting Commander)
    "146b": ("0601", "0602", "0603", "0604", "0605", "0606", "0609", "0d01", "0d02", "0d08"),  # Nacon (Revolution Pro, Compact)
    "1532": ("1000", "1004", "1007", "1008", "1009", "100a"),  # Razer Raiju series (Ultimate, Tournament)
    "9886": ("0025",),  # Astro Gaming C40 TR
    "2e95": ("7725", "9925"),  # Scuf Gaming (Vantage / Impact)
    "2c22": ("2000", "2300", "2500"),  # Qanba PS4 controllers
    "0738": ("5252", "8250", "8384"),  # Mad Catz PS4
    "2563": ("0575", "0555", "0523", "0588", "0590", "0526"),  # ShanWan clone chips commonly found in generic wireless DS4 replicas
    "0079": ("181b", "181c", "181d", "181e", "1843", "1844", "1845", "0006"),  # DragonRise / Generic wireless clones
    "057e": ("2009", "2006", "2007"),  # Switch Pro / Multi-protocol clones
    "11ff": ("3331", "0511"),  # Generic PC/PS4 Gamepads
    "0e8f": ("0003", "1008"),  # GreenAsia / PS4 clones
    "0810": ("0001", "0003"),  # Personal Communication Systems
    "12bd": ("d015", "c010"),  # Generic PS4 clones
    "20bc": ("5500", "5510"),  # Generic PS4 replicas
    "3288": ("0001", "0002"),  # Generic clone boards
}

# Blacklisted devices that should NEVER be treated as a DS4 clone (e.g. Xbox controllers without motion IMU)
BLACKLISTED_DEVICE_VENDORS = ("045e",)  # Microsoft Xbox controllers (no accelerometer)


def detect_controller_name(path: str) -> str:
    """Returns a friendly vendor / controller name based on device path identifiers."""
    p_lower = path.lower()
    if "1532" in p_lower:
        return "Razer Raiju (PS4)"
    elif "146b" in p_lower:
        return "Nacon Revolution (PS4)"
    elif "0f0d" in p_lower:
        return "Hori Controller (PS4)"
    elif "9886" in p_lower:
        return "Astro C40 TR (PS4)"
    elif "2e95" in p_lower:
        return "Scuf Controller (PS4)"
    elif "2c22" in p_lower:
        return "Qanba Controller (PS4)"
    elif "0738" in p_lower:
        return "Mad Catz (PS4)"
    elif "2563" in p_lower:
        return "ShanWan DS4 Clone"
    elif "0079" in p_lower:
        return "DragonRise DS4 Clone"
    elif "054c" in p_lower:
        return "Sony DualShock 4"
    return "Generic / Clone DS4"


def is_known_ds4_target(path: str) -> bool:
    """Returns True if the path matches an explicit VID/PID pair in KNOWN_DS4_TARGETS."""
    path_lower = path.lower()
    for vid, pids in KNOWN_DS4_TARGETS.items():
        if f"vid_{vid}" in path_lower or f"vid&{vid}" in path_lower or f"vid&0002{vid}" in path_lower:
            if any(
                f"pid_{pid}" in path_lower or f"pid&{pid}" in path_lower or f"pid_{pid}&" in path_lower
                for pid in pids
            ):
                return True
    return False


def is_compatible_ds4_path(path: str, permissive: bool = True) -> bool:
    """
    Checks if a Windows HID device path belongs to an official Sony DS4,
    a licensed third-party controller (Hori, Nacon, Razer, Astro, Scuf),
    a known clone chip (ShanWan, DragonRise), or matches permissive mode criteria.
    """
    path_lower = path.lower()

    if any(bvid in path_lower for bvid in BLACKLISTED_DEVICE_VENDORS):
        return False

    # 1. Check known vendor & product ID pairs
    if is_known_ds4_target(path_lower):
        return True

    # 2. Permissive mode: allow unknown USB/Bluetooth HID devices with VID/PID that are not blacklisted
    if permissive:
        if "kbd" in path_lower or "mou" in path_lower or "mouse" in path_lower or "keyboard" in path_lower:
            return False
        if ("vid" in path_lower and "pid" in path_lower) or "00001124" in path_lower or "bth" in path_lower or "bluetooth" in path_lower:
            return True

    return False

# Win32 Structures
class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_byte * 8),
    ]

class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("InterfaceClassGuid", GUID),
        ("Flags", wintypes.DWORD),
        ("Reserved", ctypes.POINTER(ctypes.c_ulong)),
    ]


class HIDP_CAPS(ctypes.Structure):
    _fields_ = [
        ("Usage", wintypes.USHORT),
        ("UsagePage", wintypes.USHORT),
        ("InputReportByteLength", wintypes.USHORT),
        ("OutputReportByteLength", wintypes.USHORT),
        ("FeatureReportByteLength", wintypes.USHORT),
        ("Reserved", wintypes.USHORT * 17),
        ("NumberLinkCollectionNodes", wintypes.USHORT),
        ("NumberInputButtonCaps", wintypes.USHORT),
        ("NumberInputValueCaps", wintypes.USHORT),
        ("NumberInputDataIndices", wintypes.USHORT),
        ("NumberOutputButtonCaps", wintypes.USHORT),
        ("NumberOutputValueCaps", wintypes.USHORT),
        ("NumberOutputDataIndices", wintypes.USHORT),
        ("NumberFeatureButtonCaps", wintypes.USHORT),
        ("NumberFeatureValueCaps", wintypes.USHORT),
        ("NumberFeatureDataIndices", wintypes.USHORT),
    ]


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


def _init_win32_apis():
    setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
    hid = ctypes.WinDLL("hid", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    hid.HidD_GetHidGuid.restype = None
    hid.HidD_GetHidGuid.argtypes = [ctypes.c_void_p]

    hid.HidD_GetPreparsedData.restype = wintypes.BOOL
    hid.HidD_GetPreparsedData.argtypes = [wintypes.HANDLE, ctypes.c_void_p]

    hid.HidP_GetCaps.restype = wintypes.LONG
    hid.HidP_GetCaps.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    hid.HidD_FreePreparsedData.restype = wintypes.BOOL
    hid.HidD_FreePreparsedData.argtypes = [ctypes.c_void_p]

    hid.HidD_SetOutputReport.restype = wintypes.BOOL
    hid.HidD_SetOutputReport.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]

    hid.HidD_GetFeature.restype = wintypes.BOOL
    hid.HidD_GetFeature.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]

    hid.HidD_SetFeature.restype = wintypes.BOOL
    hid.HidD_SetFeature.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.ULONG,
    ]

    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]

    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]

    kernel32.WriteFile.restype = wintypes.BOOL
    kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]

    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    kernel32.CancelIoEx.restype = wintypes.BOOL
    kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p]

    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, ctypes.c_wchar_p]

    kernel32.ResetEvent.restype = wintypes.BOOL
    kernel32.ResetEvent.argtypes = [wintypes.HANDLE]

    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]

    kernel32.GetOverlappedResult.restype = wintypes.BOOL
    kernel32.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]

    setupapi.SetupDiGetClassDevsW.restype = wintypes.HANDLE
    setupapi.SetupDiGetClassDevsW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        wintypes.HWND,
        wintypes.DWORD,
    ]

    setupapi.SetupDiEnumDeviceInterfaces.restype = wintypes.BOOL
    setupapi.SetupDiEnumDeviceInterfaces.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]

    setupapi.SetupDiGetDeviceInterfaceDetailW.restype = wintypes.BOOL
    setupapi.SetupDiGetDeviceInterfaceDetailW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]

    setupapi.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL
    setupapi.SetupDiDestroyDeviceInfoList.argtypes = [wintypes.HANDLE]

    return setupapi, hid, kernel32


if os.name == "nt":
    _setupapi, _hid, _kernel32 = _init_win32_apis()
else:
    _setupapi, _hid, _kernel32 = None, None, None


def _inspect_hid_caps(path: str) -> Optional[Tuple[int, int, int, int, int]]:
    """
    Returns (usage_page, usage, in_len, out_len, feat_len) for a Windows HID path,
    or None if inaccessible.
    """
    h = _kernel32.CreateFileW(
        path,
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if h == -1 or h == wintypes.HANDLE(-1).value:
        h = _kernel32.CreateFileW(
            path,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
    if h == -1 or h == wintypes.HANDLE(-1).value:
        h = _kernel32.CreateFileW(
            path,
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            0,
            None,
        )
    if h == -1 or h == wintypes.HANDLE(-1).value:
        return None

    info = None
    try:
        prep = ctypes.c_void_p()
        if _hid.HidD_GetPreparsedData(h, ctypes.byref(prep)):
            caps = HIDP_CAPS()
            if (_hid.HidP_GetCaps(prep, ctypes.byref(caps)) & 0xFFFFFFFF) == HIDP_STATUS_SUCCESS:
                info = (
                    int(caps.UsagePage),
                    int(caps.Usage),
                    int(caps.InputReportByteLength),
                    int(caps.OutputReportByteLength),
                    int(caps.FeatureReportByteLength),
                )
            _hid.HidD_FreePreparsedData(prep)
    except Exception:
        pass
    finally:
        _kernel32.CloseHandle(h)
    return info


def _score_hid_interface(usage_page: int, usage: int, in_len: int) -> int:
    """
    Scores an interface to ensure Gamepad / Joystick collections are preferred
    over vendor, audio, digitizer, keyboard, or mouse collections.
    """
    if usage_page != 0x01:  # Not Generic Desktop Controls (e.g. Consumer 0x0C, Touch 0x0D)
        return -1
    # Gamepad (Usage 0x05)
    if usage == 0x05:
        return 100 if in_len >= 64 else 85
    # Joystick (Usage 0x04) or Multi-axis controller (Usage 0x08)
    if usage in (0x04, 0x08):
        return 90 if in_len >= 64 else 75
    # Pointer / Generic desktop device
    if usage == 0x01:
        return 60 if in_len >= 8 else -1
    # Any other Generic Desktop with valid report length
    return 40 if in_len >= 8 else -1


def _probe_hid_gamepad_caps(path: str, is_known_target: bool = False) -> bool:
    """
    Verifies via HidD_GetPreparsedData / HidP_GetCaps whether a live Windows HID path
    is a valid Gamepad/Joystick interface.
    """
    info = _inspect_hid_caps(path)
    if not info:
        return False
    upage, usage, in_len, _, _ = info
    score = _score_hid_interface(upage, usage, in_len)
    if score > 0:
        return True
    if is_known_target and in_len >= 8 and upage == 0x01:
        return True
    return False


def find_ds4_devices(permissive: bool = True) -> List[str]:
    """
    Scans Windows PnP device interfaces for connected Sony DualShock 4 controllers,
    compatible third-party controllers (Nacon, Razer, Hori, Astro, Scuf) or clone chips.
    Returns a list of device interface paths prioritized with Gamepad interfaces first.
    Returns [] where Windows HID is unavailable (macOS / Linux).
    """
    if _hid is None or _setupapi is None:
        return []
    hid_guid = GUID()
    _hid.HidD_GetHidGuid(ctypes.byref(hid_guid))

    hdev = _setupapi.SetupDiGetClassDevsW(
        ctypes.byref(hid_guid),
        None,
        None,
        DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
    )
    if hdev == -1 or hdev == wintypes.HANDLE(-1).value:
        return []

    scored_paths: List[Tuple[int, str]] = []
    index = 0

    try:
        while True:
            idata = SP_DEVICE_INTERFACE_DATA()
            idata.cbSize = ctypes.sizeof(SP_DEVICE_INTERFACE_DATA)
            if not _setupapi.SetupDiEnumDeviceInterfaces(
                hdev, None, ctypes.byref(hid_guid), index, ctypes.byref(idata)
            ):
                break
            index += 1

            req_size = wintypes.DWORD()
            _setupapi.SetupDiGetDeviceInterfaceDetailW(
                hdev, ctypes.byref(idata), None, 0, ctypes.byref(req_size), None
            )
            if req_size.value < 8:
                continue

            # SP_DEVICE_INTERFACE_DETAIL_DATA_W: cbSize is 8 bytes on x64, 6 bytes on x86
            detail_buf = ctypes.create_string_buffer(req_size.value)
            cb_size = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
            struct.pack_into("<I", detail_buf, 0, cb_size)

            if _setupapi.SetupDiGetDeviceInterfaceDetailW(
                hdev, ctypes.byref(idata), ctypes.byref(detail_buf), req_size, None, None
            ):
                path = ctypes.wstring_at(ctypes.addressof(detail_buf) + 4)
                if is_compatible_ds4_path(path, permissive=permissive):
                    known = is_known_ds4_target(path)
                    info = _inspect_hid_caps(path)
                    if info:
                        upage, usage, in_len, _, _ = info
                        score = _score_hid_interface(upage, usage, in_len)
                        if score <= 0 and known and in_len >= 8 and upage == 0x01:
                            score = 30
                        if score > 0:
                            # Prioritize known Sony / licensed hardware slightly
                            if known:
                                score += 5
                            scored_paths.append((score, path))
    finally:
        _setupapi.SetupDiDestroyDeviceInfoList(hdev)

    # Sort descending by score so actual Gamepad interfaces are tried first
    scored_paths.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored_paths]


@dataclass
class DS4State:
    connected: bool = False
    is_usb: bool = False
    battery_pct: int = 0
    is_charging: bool = False
    accel_g: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    gyro: Tuple[int, int, int] = (0, 0, 0)
    gyro_rad_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    trigger_analog: int = 0
    buttons: Dict[str, bool] = field(default_factory=dict)
    sample_rate_hz: float = 0.0
    last_update_ts: float = 0.0
    imu_frozen: bool = False
    controller_name: str = "DualShock 4"
    psmove_game_connected: bool = False
    psmove_sphere_rgb: Tuple[int, int, int] = (0, 67, 156)
    psmove_rumble: int = 0
    psmove_rumble_applied: int = 0


_VID_RE = re.compile(r"vid[_&](?:0002)?([0-9a-f]{4})", re.IGNORECASE)
_PID_RE = re.compile(r"pid[_&]([0-9a-f]{4})", re.IGNORECASE)


def extract_vid_pid_from_path(device_path: Optional[str]) -> Tuple[int, int]:
    """Extracts integer (vid, pid) from a Windows USB or Bluetooth HID device path."""
    if not device_path:
        return 0, 0
    m_v = _VID_RE.search(device_path)
    m_p = _PID_RE.search(device_path)
    if not m_v or not m_p:
        return 0, 0
    try:
        return int(m_v.group(1), 16), int(m_p.group(1), 16)
    except ValueError:
        return 0, 0


class DS4DpadFlickController:
    """
    Translates DualShock 4 D-Pad presses into calibrated pure PS Move ZCM2 synthetic
    `Hold T + Flick` impulses (identical to Phone Controller touchpad navigation), with
    a lossless FIFO tap queue for rapid repeated clicks and smooth auto-repeat while held.
    """

    PRE_HOLD_S: float = 0.014      # >= 1 full 10 ms HID report to latch neutral T reference
    SWEEP_S: float = 0.044         # Crisp 44 ms angular impulse (4-5 HID reports)
    POST_IDLE_S: float = 0.022     # >= 2 full 10 ms neutral T=0 reports so queued taps never merge
    TOTAL_S: float = PRE_HOLD_S + SWEEP_S + POST_IDLE_S
    ANGLE_RAD: float = 0.50
    REPEAT_DELAY_S: float = 0.240
    REPEAT_INTERVAL_S: float = 0.130
    MAX_QUEUED_TAPS: int = 6

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._held_dir: Optional[str] = None
        self._next_repeat_t: float = 0.0
        self._flick_dir: Optional[str] = None
        self._flick_start_t: float = 0.0
        self._queue: Deque[str] = deque(maxlen=self.MAX_QUEUED_TAPS)

    @staticmethod
    def extract_dpad_dir(buttons: Dict[str, bool]) -> Optional[str]:
        if buttons.get("dpad_up"):
            return "up"
        if buttons.get("dpad_down"):
            return "down"
        if buttons.get("dpad_left"):
            return "left"
        if buttons.get("dpad_right"):
            return "right"
        return None

    def update(
        self,
        dpad_dir: Optional[str],
        now_s: float,
    ) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int], int, int]]:
        """
        Advances the D-Pad flick state machine at timestamp `now_s`.
        Returns `(accel_counts, gyro_counts, override_btn_mask, override_trigger)` while a
        synthetic flick pulse is active, or `None` when live DS4 IMU should pass through.
        """
        # Complete an expired flick first so a queued rapid tap starts immediately on the next tick
        if self._flick_dir is not None and (now_s - self._flick_start_t) >= self.TOTAL_S:
            if self._queue:
                self._flick_dir = self._queue.popleft()
                self._flick_start_t = now_s
            else:
                self._flick_dir = None

        if dpad_dir != self._held_dir:
            self._held_dir = dpad_dir
            if dpad_dir is not None:
                if self._flick_dir is None:
                    self._flick_dir = dpad_dir
                    self._flick_start_t = now_s
                else:
                    # Queue rapid taps instead of aborting the active flick mid-sweep (preserves clean T release!)
                    self._queue.append(dpad_dir)
                self._next_repeat_t = now_s + self.REPEAT_DELAY_S
        elif dpad_dir is not None and self._flick_dir is None and not self._queue and now_s >= self._next_repeat_t:
            self._flick_dir = dpad_dir
            self._flick_start_t = now_s
            self._next_repeat_t = now_s + self.REPEAT_INTERVAL_S

        if self._flick_dir is None:
            return None

        el = now_s - self._flick_start_t
        neutral_acc = (0, int(round(PSMOVE_ACCEL_COUNTS_PER_G)), 0)
        if el < self.PRE_HOLD_S:
            return neutral_acc, (0, 0, 0), PSMOVE_BTN_TRIGGER, 255
        if el < (self.PRE_HOLD_S + self.SWEEP_S):
            u = (el - self.PRE_HOLD_S) / self.SWEEP_S
            acc_c, gyro_c = compute_psmove_flick_counts(
                self._flick_dir, u, angle_rad=self.ANGLE_RAD, dur_s=self.SWEEP_S
            )
            return acc_c, gyro_c, PSMOVE_BTN_TRIGGER, 255
        return neutral_acc, (0, 0, 0), 0, 0


class DS4Controller:
    """
    Manages low-level Bluetooth and USB HID communication with a Sony DualShock 4 controller.
    Runs a dedicated background thread to read Report 0x01 (USB/BT) or Report 0x11 (BT Extended),
    unpacks 6-axis motion sensors (accelerometer + gyroscope) and buttons, streams them directly
    into the PlayStation Move (ZCM2) shared memory emulator (`Local\\LegacyPSMoveState`), and
    synchronizes the game's sphere RGB color & rumble back to the DualShock 4 Light Bar & motors.
    """

    DPAD_MAP = {
        0: {"up": True, "right": False, "down": False, "left": False},
        1: {"up": True, "right": True, "down": False, "left": False},
        2: {"up": False, "right": True, "down": False, "left": False},
        3: {"up": False, "right": True, "down": True, "left": False},
        4: {"up": False, "right": False, "down": True, "left": False},
        5: {"up": False, "right": False, "down": True, "left": True},
        6: {"up": False, "right": False, "down": False, "left": True},
        7: {"up": True, "right": False, "down": False, "left": True},
        8: {"up": False, "right": False, "down": False, "left": False},
    }

    DEFAULT_LED_RGB: Tuple[int, int, int] = (0, 67, 156)

    def __init__(self) -> None:
        self._handle: Optional[wintypes.HANDLE] = None
        self._read_event: Optional[wintypes.HANDLE] = None
        self._write_event: Optional[wintypes.HANDLE] = None
        self._device_path: str = ""
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._close_handles_on_exit: bool = False
        self._lock = threading.RLock()
        self._input_len: int = 64
        self._output_len: int = 32
        self._feature_len: int = 64
        self.is_usb: bool = False

        # Configurable attributes
        self.hand: str = "right"
        self.sensitivity: float = 1.0
        self.permissive_mode: bool = True
        self.sync_lightbar: bool = True
        self.psmove_grip: str = "vertical"
        self.psmove_legacy2018_buttons: bool = False
        self._psmove_streaming: bool = False

        # State snapshot
        self.state = DS4State()

        # Lightbar color (R, G, B) — Default: PlayStation Blue
        self.led_r: int = self.DEFAULT_LED_RGB[0]
        self.led_g: int = self.DEFAULT_LED_RGB[1]
        self.led_b: int = self.DEFAULT_LED_RGB[2]

        # Previous button state for edge triggering
        self._prev_buttons: Dict[str, bool] = {}

        # Callbacks
        self.on_state_update: Optional[Callable[[DS4State], None]] = None
        self.on_button_press: Optional[Callable[[str], None]] = None

    @property
    def psmove_streaming(self) -> bool:
        return self._psmove_streaming

    def set_psmove_legacy2018_buttons(self, enabled: bool) -> None:
        """Enables Cross (X) and Select (Share) PS Move ZCM2 buttons exclusively for Legacy 2018."""
        self.psmove_legacy2018_buttons = bool(enabled)

    def set_psmove_streaming(self, enabled: bool) -> None:
        """Enables or disables live DualShock 4 -> PlayStation Move ZCM2 shared memory streaming."""
        self._psmove_streaming = bool(enabled)
        if not self._psmove_streaming:
            try:
                get_psmove_bridge().write_inactive()
            except Exception:
                pass
            self.state.psmove_game_connected = False
            self.state.psmove_rumble = 0
            self.state.psmove_rumble_applied = 0
            self.state.psmove_sphere_rgb = self.DEFAULT_LED_RGB
            self.set_lightbar(*self.DEFAULT_LED_RGB)

    @property
    def is_connected(self) -> bool:
        return self._handle is not None and self.state.connected

    open_denied = False  # the last connect() found a controller that another program holds

    def connect(self, device_path: Optional[str] = None, permissive: Optional[bool] = None) -> bool:
        """
        Connects to the DualShock 4 or compatible controller (via USB or Bluetooth),
        performs handshake, and starts high-frequency HID polling.
        Returns False where Windows HID is unavailable (macOS / Linux).
        """
        if _kernel32 is None:
            return False
        with self._lock:
            if self.is_connected:
                return True

            perm = self.permissive_mode if permissive is None else permissive
            paths = [device_path] if device_path else find_ds4_devices(permissive=perm)
            self.open_denied = False
            if not paths:
                self.state.connected = False
                self.state.is_usb = False
                self.is_usb = False
                return False

            chosen_handle = None
            chosen_path = None
            in_len = 64
            out_len = 32

            for cand_path in paths:
                # Attempt Read/Write access first with FILE_FLAG_OVERLAPPED so ReadFile and
                # WriteFile never deadlock on the Windows kernel synchronous FILE_OBJECT lock.
                h = _kernel32.CreateFileW(
                    cand_path,
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    None,
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    None,
                )
                # Fallback to Read-only if access denied (common for certain Windows USB collections)
                if h == -1 or h == wintypes.HANDLE(-1).value:
                    h = _kernel32.CreateFileW(
                        cand_path,
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        None,
                        OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED,
                        None,
                    )

                if h == -1 or h == wintypes.HANDLE(-1).value:
                    if ctypes.get_last_error() in (5, 32):  # access denied / sharing: another program holds it
                        self.open_denied = True
                    continue

                # Query report lengths via HID capabilities to ensure this is the Gamepad/Motion interface
                cand_in = 64
                cand_out = 32
                cand_feat = 64
                valid_interface = False
                try:
                    prep = ctypes.c_void_p()
                    if _hid.HidD_GetPreparsedData(h, ctypes.byref(prep)):
                        caps = HIDP_CAPS()
                        if (_hid.HidP_GetCaps(prep, ctypes.byref(caps)) & 0xFFFFFFFF) == HIDP_STATUS_SUCCESS:
                            cand_in = int(caps.InputReportByteLength)
                            cand_out = int(caps.OutputReportByteLength)
                            cand_feat = int(caps.FeatureReportByteLength)
                            usage_page = int(caps.UsagePage)
                            usage = int(caps.Usage)
                            is_gamepad = (usage_page == 0x01 and usage in (0x01, 0x04, 0x05, 0x08))
                            if cand_in >= 8 and (cand_in >= 64 or is_gamepad or is_known_ds4_target(cand_path)):
                                valid_interface = True
                        _hid.HidD_FreePreparsedData(prep)
                except Exception:
                    pass

                if valid_interface:
                    chosen_handle = h
                    chosen_path = cand_path
                    in_len = cand_in
                    out_len = cand_out
                    feat_len = cand_feat
                    break
                else:
                    _kernel32.CloseHandle(h)

            if chosen_handle is None:
                self.state.connected = False
                self.state.is_usb = False
                self.is_usb = False
                return False

            self._handle = chosen_handle
            self._read_event = _kernel32.CreateEventW(None, True, False, None)
            self._write_event = _kernel32.CreateEventW(None, True, False, None)
            self._device_path = chosen_path
            self._input_len = in_len
            self._output_len = out_len
            self._feature_len = max(feat_len, 64)
            self._stop_event.clear()

            # Detect USB vs Bluetooth connection & friendly controller name
            path_lower = chosen_path.lower()
            self.is_usb = (
                "bth" not in path_lower
                and "bluetooth" not in path_lower
                and "00001124" not in path_lower
            )
            self.state.is_usb = self.is_usb
            self.state.connected = True
            self.state.controller_name = detect_controller_name(chosen_path)
            self.state.imu_frozen = False

            try:
                from sensor.session_logger import get_session_logger
                get_session_logger().log_controller_state(
                    "ds4",
                    self.state.controller_name,
                    {
                        "connection": "USB" if self.is_usb else "Bluetooth",
                        "device_path": chosen_path,
                        "input_len": in_len,
                        "output_len": out_len,
                    },
                )
                get_session_logger().map_active_controller(
                    "ds4",
                    self.state.controller_name,
                    details=f"{'USB' if self.is_usb else 'Bluetooth'}, Hand: {self.hand}",
                )
            except Exception:
                pass

            # Trigger operational mode handshake (Feature Reports 0x02, 0x05, 0x04)
            # Crucial for clone DualShock 4 and official controllers to unlock Report 0x11
            # and activate the 6-axis IMU (gyroscope + accelerometer) on Bluetooth/USB.
            self._activate_operational_mode()

            # Perform handshake + welcome rumble buzz
            self._send_output_report(
                r=self.led_r,
                g=self.led_g,
                b=self.led_b,
                rumble_small=160,
                rumble_large=100,
            )

            # Start worker thread
            thread_name = "DS4-USB-Reader" if self.is_usb else "DS4-Bluetooth-Reader"
            self._thread = threading.Thread(
                target=self._worker_loop,
                name=thread_name,
                daemon=True,
            )
            self._thread.start()

            # Schedule quiet rumble stop after 180ms
            def _stop_initial_rumble():
                time.sleep(0.18)
                with self._lock:
                    if self._handle:
                        self._send_output_report(
                            r=self.led_r,
                            g=self.led_g,
                            b=self.led_b,
                            rumble_small=0,
                            rumble_large=0,
                        )

            threading.Thread(target=_stop_initial_rumble, daemon=True).start()
            return True

    GYRO_STILL_LSB = 500.0  # about 30 degrees per second

    @staticmethod
    def quantize_imu_scale_lsb(raw_mag: float) -> float:
        """Maps a static 1G raw accelerometer magnitude to the nearest DS4/clone LSB-per-G tier."""
        if raw_mag > 12000.0:
            return 16384.0
        if raw_mag > 6000.0:
            return 8192.0
        if raw_mag > 3000.0:
            return 4096.0
        return 2048.0

    @staticmethod
    def update_imu_scale_calibration(
        raw_mag: float,
        scale_lsb: float,
        scale_locked: bool,
        rest_samples: List[float],
        prev_mag: Optional[float],
        from_candidate_scan: bool = False,
        lock_sample_count: int = 12,
        gyro_mag: float = 0.0,
    ) -> Tuple[float, bool, Optional[float]]:
        """
        Still means: the gyroscope at rest, and a steady pull close to 1 G of one of the known scales. A swing holds
        its acceleration steady for a moment too, and locked the wrong scale for the whole connection. A controller
        that rests at an odd value is accepted after five times as long.

        Locks IMU LSB/G scale once during a brief stillness window so peak dance swings
        (>1.46G on 8192 LSB/G Sony DS4) never corrupt the active scale mid-song.
        """
        if scale_locked:
            return scale_lsb, True, prev_mag

        if from_candidate_scan and 1500.0 <= raw_mag <= 35000.0:
            scale_lsb = DS4Controller.quantize_imu_scale_lsb(raw_mag)

        if 1500.0 <= raw_mag <= 22000.0:
            if prev_mag is not None and abs(raw_mag - prev_mag) <= 600.0 and gyro_mag <= DS4Controller.GYRO_STILL_LSB:
                rest_samples.append(raw_mag)
                if len(rest_samples) >= lock_sample_count:
                    ordered = sorted(rest_samples)
                    med = ordered[len(ordered) // 2]
                    near = DS4Controller.quantize_imu_scale_lsb(med)
                    if abs(med / near - 1.0) <= 0.12 or len(rest_samples) >= 5 * lock_sample_count:
                        scale_lsb = near
                        scale_locked = True
            else:
                rest_samples.clear()
            prev_mag = raw_mag

        return scale_lsb, scale_locked, prev_mag

    @staticmethod
    def resolve_imu_sample(
        data: bytes,
        default_offset: int,
        detected_imu_offset: Optional[int],
        detected_accel_is_block_a: bool,
        imu_offset_locked: bool,
        consecutive_zero_accel: int,
        is_official_sony: bool = False,
    ) -> Tuple[int, int, int, int, int, int, float, Optional[int], bool, bool, int, bool]:
        """
        Extracts (gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, raw_mag) from a HID report
        and locks the IMU byte offset once valid gravity readings are observed.

        CRITICAL: Once `imu_offset_locked` is True (e.g. after 10 valid gravity samples),
        transient 0G free-fall packets during fast dance swings (raw_mag < 200) MUST NEVER
        re-trigger the clone candidate offset scanner — doing so on Report 0x11 shifts the
        offset from byte 15 to byte 13 and misreads the 16-bit hardware timestamp as accel_x!
        """
        gyro_x = gyro_y = gyro_z = 0
        acc_x = acc_y = acc_z = 0
        active_offset = detected_imu_offset if detected_imu_offset is not None else default_offset

        if active_offset >= 0 and len(data) >= active_offset + 12:
            s1, s2, s3, s4, s5, s6 = struct.unpack_from("<hhhhhh", data, active_offset)
            if detected_accel_is_block_a:
                acc_x, acc_y, acc_z = s1, s2, s3
                gyro_x, gyro_y, gyro_z = s4, s5, s6
            else:
                gyro_x, gyro_y, gyro_z = s1, s2, s3
                acc_x, acc_y, acc_z = s4, s5, s6

        raw_mag = math.sqrt(float(acc_x * acc_x + acc_y * acc_y + acc_z * acc_z))
        from_candidate_scan = False

        if raw_mag >= 200.0:
            consecutive_zero_accel = 0
            if detected_imu_offset is None and default_offset >= 0:
                detected_imu_offset = default_offset
            if raw_mag >= 1500.0 and detected_imu_offset is not None:
                imu_offset_locked = True
            return (
                gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, raw_mag,
                detected_imu_offset, detected_accel_is_block_a, imu_offset_locked,
                consecutive_zero_accel, from_candidate_scan,
            )

        # raw_mag < 200.0: either a normal 0G free-fall moment mid-dance, or an uninitialized clone offset
        consecutive_zero_accel += 1

        # Once locked (or on official Sony hardware with valid default offset, or before 5 consecutive zeroes),
        # treat low magnitude as genuine 0G free-fall and NEVER corrupt the locked byte offset.
        if imu_offset_locked or consecutive_zero_accel < 5:
            return (
                gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, raw_mag,
                detected_imu_offset, detected_accel_is_block_a, imu_offset_locked,
                consecutive_zero_accel, from_candidate_scan,
            )

        # Clone fallback offset scan (only when unlocked and persistently zero)
        candidate_offsets = []
        if default_offset >= 0:
            candidate_offsets.append(default_offset)
        for off in (15, 13, 12, 14, 16, 17, 19, 21, 23):
            if off not in candidate_offsets:
                candidate_offsets.append(off)

        for c_off in candidate_offsets:
            if len(data) >= c_off + 12:
                cs1, cs2, cs3, cs4, cs5, cs6 = struct.unpack_from("<hhhhhh", data, c_off)
                mag_a = math.sqrt(float(cs1 * cs1 + cs2 * cs2 + cs3 * cs3))
                mag_b = math.sqrt(float(cs4 * cs4 + cs5 * cs5 + cs6 * cs6))
                # Check Block B first (standard Sony DS4 layout: gyro then accel)
                if 1500.0 <= mag_b <= 35000.0 and mag_b >= mag_a * 0.7:
                    detected_imu_offset = c_off
                    detected_accel_is_block_a = False
                    imu_offset_locked = True
                    gyro_x, gyro_y, gyro_z = cs1, cs2, cs3
                    acc_x, acc_y, acc_z = cs4, cs5, cs6
                    raw_mag = mag_b
                    consecutive_zero_accel = 0
                    from_candidate_scan = True
                    break
                # Check Block A (Clone InvenSense / ShanWan layout — never on official Sony VID 054C)
                if not is_official_sony and 1500.0 <= mag_a <= 35000.0:
                    detected_imu_offset = c_off
                    detected_accel_is_block_a = True
                    imu_offset_locked = True
                    acc_x, acc_y, acc_z = cs1, cs2, cs3
                    gyro_x, gyro_y, gyro_z = cs4, cs5, cs6
                    raw_mag = mag_a
                    consecutive_zero_accel = 0
                    from_candidate_scan = True
                    break

        return (
            gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, raw_mag,
            detected_imu_offset, detected_accel_is_block_a, imu_offset_locked,
            consecutive_zero_accel, from_candidate_scan,
        )

    def disconnect(self) -> None:
        """Safely shuts down HID polling, marks PS Move inactive, turns off lightbar, joins worker thread, and closes handle."""
        self._psmove_streaming = False
        try:
            get_psmove_bridge().write_inactive()
        except Exception:
            pass
        self._stop_event.set()
        with self._lock:
            h_active = self._handle
            if h_active and _kernel32 is not None:
                try:
                    # Cancel any pending synchronous ReadFile calls FIRST so the worker exits
                    # without deadlocking against a synchronous WriteFile/SetOutputReport.
                    _kernel32.CancelIoEx(h_active, None)
                except Exception:
                    pass
            worker = self._thread

        # Join worker thread BEFORE sending final LED-off report and closing handle
        if worker and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.5)

        worker_stopped = (worker is None or not worker.is_alive())
        with self._lock:
            self._thread = None
            if not worker_stopped:
                # Delegate handle cleanup to _worker_loop finally so kernel handles never leak on join timeout
                self._close_handles_on_exit = True
            if self._handle and worker_stopped:
                try:
                    # Handle is now uncontended; safely turn off lightbar and rumble
                    self._send_output_report(r=0, g=0, b=0, rumble_small=0, rumble_large=0)
                except Exception:
                    pass
                try:
                    if _kernel32 is not None:
                        _kernel32.CloseHandle(self._handle)
                except Exception:
                    pass
                self._handle = None
            if worker_stopped and _kernel32 is not None:
                for ev_attr in ("_read_event", "_write_event"):
                    ev = getattr(self, ev_attr, None)
                    if ev:
                        try:
                            _kernel32.CloseHandle(ev)
                        except Exception:
                            pass
                        setattr(self, ev_attr, None)

            self.state.connected = False
            self.state.is_usb = False
            self.state.sample_rate_hz = 0.0
            self.state.imu_frozen = False
            self.state.controller_name = "DualShock 4"
            self.is_usb = False

    def set_lightbar(self, r: int, g: int, b: int) -> None:
        """Updates the lightbar RGB color on the controller."""
        self.led_r = max(0, min(255, int(r)))
        self.led_g = max(0, min(255, int(g)))
        self.led_b = max(0, min(255, int(b)))
        with self._lock:
            if self._handle:
                self._send_output_report(r=self.led_r, g=self.led_g, b=self.led_b)

    def trigger_rumble(self, small: int = 150, large: int = 120, duration_sec: float = 0.25) -> None:
        """Triggers a non-blocking haptic rumble vibration pulse."""
        def _rumble_task():
            with self._lock:
                if self._handle:
                    self._send_output_report(
                        r=self.led_r,
                        g=self.led_g,
                        b=self.led_b,
                        rumble_small=small,
                        rumble_large=large,
                    )
            time.sleep(max(0.05, float(duration_sec)))
            with self._lock:
                if self._handle:
                    self._send_output_report(
                        r=self.led_r,
                        g=self.led_g,
                        b=self.led_b,
                        rumble_small=0,
                        rumble_large=0,
                    )

        threading.Thread(target=_rumble_task, daemon=True).start()

    def _activate_operational_mode(self) -> None:
        """
        Sends Feature Reports 0x02 and 0x05 (and 0x04) via HidD_GetFeature / HidD_SetFeature.
        This is the standard Linux kernel / WebHID / DS4Windows handshake that commands
        the DualShock 4 (both official Sony and clones/replicas) to transition from
        power-saving basic mode (Report 0x01, no IMU) into full operational mode
        (Report 0x11, high-frequency 6-axis IMU gyro + accel).
        """
        if not self._handle:
            return

        feat_len = max(getattr(self, "_feature_len", 64), 64)

        # 1. Feature Report 0x02: Unlock full operational mode
        try:
            buf_feat2 = (ctypes.c_ubyte * feat_len)()
            buf_feat2[0] = 0x02
            _hid.HidD_GetFeature(self._handle, ctypes.byref(buf_feat2), feat_len)
            _hid.HidD_SetFeature(self._handle, ctypes.byref(buf_feat2), feat_len)
        except Exception:
            pass

        # 2. Feature Report 0x05: Query gyro/accel calibration
        try:
            buf_feat5 = (ctypes.c_ubyte * feat_len)()
            buf_feat5[0] = 0x05
            _hid.HidD_GetFeature(self._handle, ctypes.byref(buf_feat5), feat_len)
            _hid.HidD_SetFeature(self._handle, ctypes.byref(buf_feat5), feat_len)
        except Exception:
            pass

        # 3. Feature Report 0x04: Alternative handshake for certain clone chips
        try:
            buf_feat4 = (ctypes.c_ubyte * feat_len)()
            buf_feat4[0] = 0x04
            _hid.HidD_GetFeature(self._handle, ctypes.byref(buf_feat4), feat_len)
            _hid.HidD_SetFeature(self._handle, ctypes.byref(buf_feat4), feat_len)
        except Exception:
            pass

    def _write_file_overlapped(self, c_buf: Any, size: int, timeout_ms: int = 250) -> bool:
        """Non-deadlocking overlapped WriteFile with bounded timeout."""
        if not self._handle or _kernel32 is None:
            return False
        written = wintypes.DWORD(0)
        ov = OVERLAPPED()
        ov.hEvent = self._write_event
        if self._write_event:
            _kernel32.ResetEvent(self._write_event)
        res = _kernel32.WriteFile(
            self._handle, ctypes.byref(c_buf), size, ctypes.byref(written), ctypes.byref(ov)
        )
        if res:
            return written.value > 0
        err = ctypes.get_last_error()
        if err == ERROR_IO_PENDING and self._write_event:
            w = _kernel32.WaitForSingleObject(self._write_event, timeout_ms)
            if w == WAIT_OBJECT_0:
                ok = _kernel32.GetOverlappedResult(self._handle, ctypes.byref(ov), ctypes.byref(written), False)
                return bool(ok and written.value > 0)
            _kernel32.CancelIoEx(self._handle, ctypes.byref(ov))
            _kernel32.GetOverlappedResult(self._handle, ctypes.byref(ov), ctypes.byref(written), True)
        return False

    def _send_output_report(
        self,
        r: int,
        g: int,
        b: int,
        rumble_small: int = 0,
        rumble_large: int = 0,
    ) -> bool:
        """Constructs and sends Output Report (Report 0x05 for USB/BT or Report 0x11 for BT Extended)."""
        if not self._handle:
            return False
        if extract_vid_pid_from_path(self._device_path)[1] in DUALSENSE_PIDS:
            return False  # DualSense uses a different output format; DS4 reports would be rejected

        # DS4 over USB exclusively uses 32-byte Output Report 0x05.
        # Bluetooth DS4 uses either 32-byte Report 0x05 or 78-byte Report 0x11.
        use_report_05 = self.is_usb or (self._output_len == 32)

        if use_report_05:
            # 32-byte Output Report 0x05 (Standard USB and Windows Bluetooth DS4 driver)
            out_rep = bytearray(32)
            out_rep[0] = 0x05
            out_rep[1] = 0x07  # Enable rumble motors and RGB lightbar
            out_rep[4] = max(0, min(255, int(rumble_small)))
            out_rep[5] = max(0, min(255, int(rumble_large)))
            out_rep[6] = max(0, min(255, int(r)))
            out_rep[7] = max(0, min(255, int(g)))
            out_rep[8] = max(0, min(255, int(b)))

            c_buf = (ctypes.c_ubyte * 32)(*out_rep)
            res = self._write_file_overlapped(c_buf, 32)
            # Crucial for USB on Windows: USB DS4 has no interrupt OUT endpoint,
            # so WriteFile fails and HidD_SetOutputReport is required.
            if not res:
                res = _hid.HidD_SetOutputReport(self._handle, ctypes.byref(c_buf), 32)
            return bool(res)
        else:
            # 78-byte Extended Output Report 0x11 with IEEE 802.3 CRC-32
            out_rep = bytearray(78)
            out_rep[0] = 0x11
            out_rep[1] = 0xC0  # Polling rate & streaming flags
            out_rep[2] = 0x20
            out_rep[3] = 0x07  # Enable rumble small/large and lightbar
            out_rep[6] = max(0, min(255, int(rumble_small)))
            out_rep[7] = max(0, min(255, int(rumble_large)))
            out_rep[8] = max(0, min(255, int(r)))
            out_rep[9] = max(0, min(255, int(g)))
            out_rep[10] = max(0, min(255, int(b)))

            crc = zlib.crc32(bytes([0xA2]) + bytes(out_rep[:74])) & 0xFFFFFFFF
            out_rep[74:78] = struct.pack("<I", crc)

            c_buf = (ctypes.c_ubyte * 78)(*out_rep)
            res = self._write_file_overlapped(c_buf, 78)
            if not res:
                res = _hid.HidD_SetOutputReport(self._handle, ctypes.byref(c_buf), 78)

            # If 78-byte Output Report failed on Bluetooth (typical for clones),
            # fall back to 32-byte Output Report 0x05 which clones accept!
            if not res:
                out_rep_05 = bytearray(32)
                out_rep_05[0] = 0x05
                out_rep_05[1] = 0x07
                out_rep_05[4] = max(0, min(255, int(rumble_small)))
                out_rep_05[5] = max(0, min(255, int(rumble_large)))
                out_rep_05[6] = max(0, min(255, int(r)))
                out_rep_05[7] = max(0, min(255, int(g)))
                out_rep_05[8] = max(0, min(255, int(b)))
                c_buf_05 = (ctypes.c_ubyte * 32)(*out_rep_05)
                res = _hid.HidD_SetOutputReport(self._handle, ctypes.byref(c_buf_05), 32)

            return bool(res)

    def _worker_loop(self) -> None:
        """
        High-frequency background reader supporting Report 0x01, Report 0x11..0x19,
        Report 0x31, and clone reports with rest-locked IMU offset & scale detection.
        """
        try:
            self._run_worker_poll_loop()
        finally:
            unexpected_disconnect = False
            with self._lock:
                # Close handles on unexpected physical disconnect OR when disconnect() join timed out
                if not self._stop_event.is_set() or self._close_handles_on_exit:
                    unexpected_disconnect = not self._stop_event.is_set()
                    self._close_handles_on_exit = False
                    for attr in ("_handle", "_read_event", "_write_event"):
                        h = getattr(self, attr, None)
                        if h:
                            try:
                                _kernel32.CloseHandle(h)
                            except Exception:
                                pass
                            setattr(self, attr, None)
                self.state.connected = False
                self.state.is_usb = False
                self.state.sample_rate_hz = 0.0
                self.state.imu_frozen = False
                self.is_usb = False
            if unexpected_disconnect:
                try:
                    get_psmove_bridge().write_inactive()
                except Exception:
                    pass

    def _read_hid_report(
        self,
        buf: ctypes.Array,
        buf_len: int,
        bytes_read: wintypes.DWORD,
        read_ov: OVERLAPPED,
    ) -> Tuple[str, bytes]:
        """Reads a single overlapped HID input report (200 ms timeout).

        Returns a ``(status, data)`` tuple where *status* is one of
        ``"ok"``, ``"timeout"``, ``"short"``, or ``"disconnect"``.
        """
        with self._lock:
            h_cur = self._handle
            ev_cur = self._read_event
        if not h_cur:
            return "disconnect", b""
        bytes_read.value = 0
        read_ov.Internal = 0
        read_ov.InternalHigh = 0
        read_ov.Offset = 0
        read_ov.OffsetHigh = 0
        read_ov.hEvent = ev_cur
        if ev_cur:
            _kernel32.ResetEvent(ev_cur)
        res = _kernel32.ReadFile(
            h_cur, ctypes.byref(buf), buf_len, ctypes.byref(bytes_read), ctypes.byref(read_ov)
        )
        if not res:
            err = ctypes.get_last_error()
            if err == ERROR_IO_PENDING and ev_cur:
                w = _kernel32.WaitForSingleObject(ev_cur, 200)
                if w == WAIT_TIMEOUT:
                    _kernel32.CancelIoEx(h_cur, ctypes.byref(read_ov))
                    _kernel32.GetOverlappedResult(h_cur, ctypes.byref(read_ov), ctypes.byref(bytes_read), True)
                    return "timeout", b""
                if w != WAIT_OBJECT_0:
                    return "disconnect", b""
                ok = _kernel32.GetOverlappedResult(h_cur, ctypes.byref(read_ov), ctypes.byref(bytes_read), False)
                if not ok or bytes_read.value == 0:
                    return "disconnect", b""
            else:
                return "disconnect", b""
        elif bytes_read.value == 0:
            return "disconnect", b""

        data = bytes(buf[: bytes_read.value])
        if len(data) < 8:
            return "short", b""
        return "ok", data

    @classmethod
    def _parse_hid_report_layout(
        cls,
        data: bytes,
        is_dualsense: bool,
    ) -> Tuple[Dict[str, bool], int, int, bool, int]:
        """Extracts buttons, analog R2 trigger, battery percent/charging, and default IMU offset."""
        rep_id = data[0]
        if (rep_id == 0x01 and is_dualsense and len(data) >= 54) or (rep_id == 0x31 and len(data) >= 55):
            # DualSense full report: same body, shifted one byte by the Bluetooth sequence tag.
            # (Its short Bluetooth 0x01 report matches the DS4 basic layout below.)
            base = 1 if rep_id == 0x01 else 2
            dpad_byte = data[base + 7]
            btn_byte1 = data[base + 8]
            btn_byte2 = data[base + 9]
            r2_analog_raw = data[base + 5]
            batt_byte = data[base + 52]
            default_offset = base + 15
        elif rep_id == 0x01:
            # Standard USB / Bluetooth basic report
            dpad_byte = data[5] if len(data) > 5 else 0x08
            btn_byte1 = data[6] if len(data) > 6 else 0
            btn_byte2 = data[7] if len(data) > 7 else 0
            r2_analog_raw = data[9] if len(data) > 9 else -1
            batt_byte = data[30] if len(data) > 30 else 0
            default_offset = 13
        elif 0x11 <= rep_id < 0x20:
            # Extended Bluetooth reports (0x11 through 0x19)
            dpad_byte = data[7] if len(data) > 7 else 0x08
            btn_byte1 = data[8] if len(data) > 8 else 0
            btn_byte2 = data[9] if len(data) > 9 else 0
            r2_analog_raw = data[11] if len(data) > 11 else -1
            batt_byte = data[32] if len(data) > 32 else 0
            default_offset = 15
        elif len(data) >= 64:
            # Raw report without Report ID (data[0] is Stick X)
            dpad_byte = data[4] if len(data) > 4 else 0x08
            btn_byte1 = data[5] if len(data) > 5 else 0
            btn_byte2 = data[6] if len(data) > 6 else 0
            r2_analog_raw = data[8] if len(data) > 8 else -1
            batt_byte = data[29] if len(data) > 29 else 0
            default_offset = 12
        else:
            # Truncated basic Bluetooth report (e.g. 9 or 10 bytes)
            dpad_byte = data[5] if len(data) > 5 else 0x08
            btn_byte1 = data[6] if len(data) > 6 else 0
            btn_byte2 = data[7] if len(data) > 7 else 0
            r2_analog_raw = -1
            batt_byte = 0
            default_offset = -1

        dpad_dict = cls.DPAD_MAP.get(dpad_byte & 0x0F, cls.DPAD_MAP[8])
        btn_r2 = bool(btn_byte1 & 0x08)
        trigger_val = r2_analog_raw if r2_analog_raw >= 0 else (255 if btn_r2 else 0)
        if btn_r2 and trigger_val < 200:
            trigger_val = 255

        curr_buttons = {
            "cross": bool(dpad_byte & 0x20),
            "circle": bool(dpad_byte & 0x40),
            "square": bool(dpad_byte & 0x10),
            "triangle": bool(dpad_byte & 0x80),
            "dpad_up": dpad_dict["up"],
            "dpad_down": dpad_dict["down"],
            "dpad_left": dpad_dict["left"],
            "dpad_right": dpad_dict["right"],
            "l1": bool(btn_byte1 & 0x01),
            "r1": bool(btn_byte1 & 0x02),
            "l2": bool(btn_byte1 & 0x04),
            "r2": btn_r2,
            "share": bool(btn_byte1 & 0x10),
            "options": bool(btn_byte1 & 0x20),
            "ps": bool(btn_byte2 & 0x01),
            "touchpad": bool(btn_byte2 & 0x02),
        }
        batt_level = min(100, (batt_byte & 0x0F) * 10)
        is_charging = bool(batt_byte & 0x10)
        return curr_buttons, trigger_val, batt_level, is_charging, default_offset

    def _publish_psmove_sample(
        self,
        psmove_bridge,
        imu_lpf: "DS4ImuAntiAliasFilter",
        dpad_flick: DS4DpadFlickController,
        raw_accel: Tuple[float, float, float],
        gyro_rad: Tuple[float, float, float],
        curr_buttons: Dict[str, bool],
        trigger_val: int,
        batt_level: int,
        is_charging: bool,
        now: float,
        conn_vid: int,
        conn_pid: int,
        pub_state: dict,
    ) -> None:
        """Streams anti-aliased 6-axis IMU + native PS Move buttons + D-Pad flicks to Shared Memory."""
        filt_accel, filt_gyro = imu_lpf.update(raw_accel, gyro_rad, now)
        dpad_dir = dpad_flick.extract_dpad_dir(curr_buttons)
        flick_override = dpad_flick.update(dpad_dir, now)
        batt_code = encode_psmove_battery(batt_level, is_charging=is_charging)

        if flick_override is not None:
            f_acc, f_gyro, f_btn, f_trig = flick_override
            pub_state["last_psmove_pub"] = now
            pub_state["last_psmove_btn_mask"] = f_btn
            pub_state["last_psmove_trig"] = f_trig
            pub_state["last_psmove_batt"] = batt_code
            psmove_bridge.write_state(
                active=True,
                accel_counts=f_acc,
                gyro_counts=f_gyro,
                buttons_mask=f_btn,
                trigger_analog=f_trig,
                battery_code=batt_code,
                flags=PSMOVE_FLAG_HIDE_DS4,
                hide_vid=conn_vid,
                hide_pid=conn_pid,
            )
            return

        # Physical DS4 is hidden from game DirectInput/HID via PSMOVE_FLAG_HIDE_DS4,
        # so full native PS Move face/system buttons are safely enabled with zero double-firing.
        btn_mask = buttons_dict_to_psmove_mask(
            curr_buttons,
            trigger_analog=trigger_val,
            include_menu_face_buttons=True,
        )
        state_edge = (
            btn_mask != pub_state["last_psmove_btn_mask"]
            or abs(trigger_val - pub_state["last_psmove_trig"]) >= 4
            or batt_code != pub_state["last_psmove_batt"]
        )
        if state_edge or (now - pub_state["last_psmove_pub"]) >= 0.005:
            pub_state["last_psmove_pub"] = now
            pub_state["last_psmove_btn_mask"] = btn_mask
            pub_state["last_psmove_trig"] = trigger_val
            pub_state["last_psmove_batt"] = batt_code
            acc_counts, gyro_counts = ds4_to_psmove_imu(
                filt_accel,
                filt_gyro,
                grip=self.psmove_grip,
            )
            pub_state["last_acc_counts"] = acc_counts
            psmove_bridge.write_state(
                active=True,
                accel_counts=acc_counts,
                gyro_counts=gyro_counts,
                buttons_mask=btn_mask,
                trigger_analog=trigger_val,
                battery_code=batt_code,
                flags=PSMOVE_FLAG_HIDE_DS4,
                hide_vid=conn_vid,
                hide_pid=conn_pid,
            )

    def _log_rumble_transition(
        self,
        now: float,
        game_rumble_now: int,
        ctrl_rumble_now: int,
        fb_seq: int,
        out_reports: int,
        fb_state: dict,
    ) -> None:
        """Tracks pulse duration/peaks and logs DS4 rumble state changes to the session logger."""
        prev_g = fb_state["prev_log_game_rumble"]
        prev_c = fb_state["prev_log_ctrl_rumble"]
        if game_rumble_now == prev_g and ctrl_rumble_now == prev_c:
            return

        pulse_dur_ms = None
        peak_g = None
        peak_c = None
        was_active = prev_g > 0 or prev_c > 0
        is_active = game_rumble_now > 0 or ctrl_rumble_now > 0
        if not was_active and is_active:
            fb_state["rumble_pulse_start_t"] = now
            fb_state["rumble_peak_game"] = game_rumble_now
            fb_state["rumble_peak_ctrl"] = ctrl_rumble_now
        elif was_active and is_active:
            fb_state["rumble_peak_game"] = max(fb_state["rumble_peak_game"], game_rumble_now)
            fb_state["rumble_peak_ctrl"] = max(fb_state["rumble_peak_ctrl"], ctrl_rumble_now)
        elif was_active and not is_active:
            start_t = fb_state["rumble_pulse_start_t"]
            pulse_dur_ms = (now - start_t) * 1000.0 if start_t > 0.0 else 0.0
            peak_g = fb_state["rumble_peak_game"]
            peak_c = fb_state["rumble_peak_ctrl"]
            fb_state["rumble_pulse_start_t"] = 0.0
            fb_state["rumble_peak_game"] = 0
            fb_state["rumble_peak_ctrl"] = 0

        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().log_rumble_event(
                source="ds4",
                game_rumble=game_rumble_now,
                ctrl_rumble=ctrl_rumble_now,
                prev_game_rumble=prev_g,
                prev_ctrl_rumble=prev_c,
                duration_ms=pulse_dur_ms,
                peak_game=peak_g,
                peak_ctrl=peak_c,
                rgb=self.state.psmove_sphere_rgb,
                slot=1,
                fb_seq=fb_seq,
                output_reports=out_reports,
            )
        except Exception:
            pass
        fb_state["prev_log_game_rumble"] = game_rumble_now
        fb_state["prev_log_ctrl_rumble"] = ctrl_rumble_now

    def _poll_and_sync_psmove_feedback(self, psmove_bridge, now: float, fb_state: dict) -> None:
        """Polls Game -> Sensor feedback (~60 Hz) to sync PS Move sphere RGB & rumble to DS4."""
        fb = psmove_bridge.read_feedback()
        game_conn = bool(fb.get("game_connected", False))
        fb_seq = int(fb.get("fb_seq", 0))
        out_reports = int(fb.get("output_reports", 0))
        sphere_rgb = tuple(fb.get("led_rgb", self.DEFAULT_LED_RGB))
        rumble_val = int(fb.get("rumble", 0))
        game_rumble_now = rumble_val if game_conn else 0

        self.state.psmove_game_connected = game_conn
        self.state.psmove_rumble = game_rumble_now
        if game_conn and any(c > 0 for c in sphere_rgb):
            self.state.psmove_sphere_rgb = sphere_rgb
        elif not game_conn:
            self.state.psmove_sphere_rgb = self.DEFAULT_LED_RGB

        if self.sync_lightbar:
            if game_conn and fb_seq != fb_state["last_fb_seq"]:
                fb_state["last_fb_seq"] = fb_seq
                lr, lg, lb = sphere_rgb if any(c > 0 for c in sphere_rgb) else self.DEFAULT_LED_RGB
                target_out = (lr, lg, lb, rumble_val)
                if target_out != fb_state["last_applied_output"]:
                    fb_state["last_applied_output"] = target_out
                    self.led_r, self.led_g, self.led_b = lr, lg, lb
                    with self._lock:
                        if self._handle and not self._stop_event.is_set():
                            self._send_output_report(
                                r=lr,
                                g=lg,
                                b=lb,
                                rumble_small=rumble_val,
                                rumble_large=rumble_val,
                            )
            elif fb_state["last_game_connected"] and not game_conn:
                # Game closed PS Move handle -> restore PlayStation Blue & stop rumble
                dr, dg, db = self.DEFAULT_LED_RGB
                self.led_r, self.led_g, self.led_b = dr, dg, db
                fb_state["last_applied_output"] = (dr, dg, db, 0)
                with self._lock:
                    if self._handle and not self._stop_event.is_set():
                        self._send_output_report(r=dr, g=dg, b=db, rumble_small=0, rumble_large=0)

        last_out = fb_state["last_applied_output"]
        ctrl_rumble_now = int(last_out[3]) if (game_conn and self.sync_lightbar and last_out is not None) else 0
        self.state.psmove_rumble_applied = ctrl_rumble_now
        self._log_rumble_transition(now, game_rumble_now, ctrl_rumble_now, fb_seq, out_reports, fb_state)
        fb_state["last_game_connected"] = game_conn

    def _run_worker_poll_loop(self) -> None:
        buf_len = max(64, self._input_len)
        buf = (ctypes.c_ubyte * buf_len)()
        bytes_read = wintypes.DWORD()

        psmove_bridge = get_psmove_bridge()
        last_out_refresh = time.perf_counter()
        last_wake_poke = time.perf_counter()
        last_fb_poll = time.perf_counter()

        samples_count = 0
        samples_time_start = time.perf_counter()
        consecutive_zero_accel = 0

        # Rest-locked IMU offset & LSB scale detector for Sony DS4 & clones
        detected_imu_offset: Optional[int] = None
        detected_accel_is_block_a: bool = False
        imu_offset_locked: bool = False
        is_official_sony: bool = ("054c" in (self._device_path or "").lower())
        detected_scale_lsb: float = 8192.0
        scale_locked: bool = False
        rest_mag_samples: List[float] = []
        prev_raw_mag: Optional[float] = None

        # Auto gyro zero-bias estimator during brief stillness (prevents PS Move menu flick drift)
        gyro_bias = [0.0, 0.0, 0.0]
        gyro_bias_samples: List[Tuple[int, int, int]] = []
        gyro_bias_locked = False

        # Anti-aliasing filter (35 Hz LPF) & D-Pad -> synthetic PS Move flick navigator
        imu_lpf = DS4ImuAntiAliasFilter(cutoff_hz=35.0)
        dpad_flick = DS4DpadFlickController()
        conn_vid, conn_pid = extract_vid_pid_from_path(self._device_path)
        is_dualsense = conn_vid == SONY_VID and conn_pid in DUALSENSE_PIDS
        stall_neutralized = False
        pub_state = {
            "last_acc_counts": None,
            "last_psmove_pub": 0.0,
            "last_psmove_btn_mask": -1,
            "last_psmove_trig": -1,
            "last_psmove_batt": -1,
        }
        fb_state = {
            "last_fb_seq": -1,
            "last_game_connected": False,
            "last_applied_output": (self.led_r, self.led_g, self.led_b, 0),
            "prev_log_game_rumble": 0,
            "prev_log_ctrl_rumble": 0,
            "rumble_pulse_start_t": 0.0,
            "rumble_peak_game": 0,
            "rumble_peak_ctrl": 0,
        }

        self.state.connected = True
        self.state.is_usb = self.is_usb

        read_ov = OVERLAPPED()
        while not self._stop_event.is_set():
            read_status, data = self._read_hid_report(buf, buf_len, bytes_read, read_ov)
            if read_status == "disconnect":
                break
            if read_status == "timeout":
                # Link stalled for 200 ms: stop the game from replaying the last swing's gyro
                if self._psmove_streaming and pub_state["last_acc_counts"] is not None and not stall_neutralized:
                    stall_neutralized = True
                    pub_state["last_psmove_btn_mask"] = -1
                    psmove_bridge.write_state(
                        active=True,
                        accel_counts=pub_state["last_acc_counts"],
                        gyro_counts=(0, 0, 0),
                        buttons_mask=0,
                        trigger_analog=0,
                        battery_code=max(0, pub_state["last_psmove_batt"]),
                        flags=PSMOVE_FLAG_HIDE_DS4,
                        hide_vid=conn_vid,
                        hide_pid=conn_pid,
                    )
                continue
            if read_status == "short":
                continue

            now = time.perf_counter()
            stall_neutralized = False
            curr_buttons, trigger_val, batt_level, is_charging, default_offset = self._parse_hid_report_layout(
                data, is_dualsense
            )

            (
                gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, raw_mag,
                detected_imu_offset, detected_accel_is_block_a, imu_offset_locked,
                consecutive_zero_accel, from_candidate_scan,
            ) = self.resolve_imu_sample(
                data=data,
                default_offset=default_offset,
                detected_imu_offset=detected_imu_offset,
                detected_accel_is_block_a=detected_accel_is_block_a,
                imu_offset_locked=imu_offset_locked,
                consecutive_zero_accel=consecutive_zero_accel,
                is_official_sony=is_official_sony,
            )
            if raw_mag >= 200.0:
                detected_scale_lsb, scale_locked, prev_raw_mag = self.update_imu_scale_calibration(
                    raw_mag,
                    detected_scale_lsb,
                    scale_locked,
                    rest_mag_samples,
                    prev_raw_mag,
                    from_candidate_scan=from_candidate_scan,
                    lock_sample_count=60,
                    gyro_mag=math.sqrt(float(gyro_x * gyro_x + gyro_y * gyro_y + gyro_z * gyro_z)),
                )

            # If controller is streaming zeroes (sleeping IMU on BT clone),
            # trigger Feature Report 0x02 and output report poke every 0.8s to wake it up!
            if consecutive_zero_accel >= 15 and (now - last_wake_poke) > 0.8:
                last_wake_poke = now

                def _wake_poke():
                    with self._lock:
                        if self._handle and not self._stop_event.is_set():
                            self._activate_operational_mode()
                            self._send_output_report(self.led_r, self.led_g, self.led_b)

                threading.Thread(target=_wake_poke, daemon=True).start()

            # Hardware scaling into calibrated G-forces
            raw_ax = (acc_x / detected_scale_lsb) * self.sensitivity
            raw_ay = (acc_y / detected_scale_lsb) * self.sensitivity
            raw_az = (acc_z / detected_scale_lsb) * self.sensitivity
            accel_ax, accel_ay, accel_az = round(raw_ax, 4), round(raw_ay, 4), round(raw_az, 4)

            accel_mag = math.sqrt(accel_ax * accel_ax + accel_ay * accel_ay + accel_az * accel_az)
            if accel_mag < 0.05:
                if consecutive_zero_accel >= 40 and not self.state.imu_frozen:
                    self.state.imu_frozen = True
            elif self.state.imu_frozen:
                self.state.imu_frozen = False

            # Resting gyroscope zero-bias calibration (auto-locks after ~50 still samples)
            if not gyro_bias_locked:
                if abs(gyro_x) < 180 and abs(gyro_y) < 180 and abs(gyro_z) < 180:
                    gyro_bias_samples.append((gyro_x, gyro_y, gyro_z))
                    if len(gyro_bias_samples) >= 50:
                        n_b = float(len(gyro_bias_samples))
                        gyro_bias[0] = sum(s[0] for s in gyro_bias_samples) / n_b
                        gyro_bias[1] = sum(s[1] for s in gyro_bias_samples) / n_b
                        gyro_bias[2] = sum(s[2] for s in gyro_bias_samples) / n_b
                        gyro_bias_locked = True
                else:
                    gyro_bias_samples.clear()

            gx_rad = ((gyro_x - gyro_bias[0]) / DS4_GYRO_LSB_PER_RAD_S) * self.sensitivity
            gy_rad = ((gyro_y - gyro_bias[1]) / DS4_GYRO_LSB_PER_RAD_S) * self.sensitivity
            gz_rad = ((gyro_z - gyro_bias[2]) / DS4_GYRO_LSB_PER_RAD_S) * self.sensitivity

            # Edge triggering for button press callbacks & session log
            for btn_name, is_pressed in curr_buttons.items():
                if is_pressed and not self._prev_buttons.get(btn_name, False):
                    self._handle_button_press(btn_name)
            self._prev_buttons = curr_buttons

            if self._psmove_streaming:
                self._publish_psmove_sample(
                    psmove_bridge,
                    imu_lpf,
                    dpad_flick,
                    (raw_ax, raw_ay, raw_az),
                    (gx_rad, gy_rad, gz_rad),
                    curr_buttons,
                    trigger_val,
                    batt_level,
                    is_charging,
                    now,
                    conn_vid,
                    conn_pid,
                    pub_state,
                )
                if (now - last_fb_poll) >= 0.016:
                    last_fb_poll = now
                    self._poll_and_sync_psmove_feedback(psmove_bridge, now, fb_state)

            # Update sample rate counter
            samples_count += 1
            elapsed = now - samples_time_start
            if elapsed >= 0.5:
                self.state.sample_rate_hz = round(samples_count / elapsed, 1)
                samples_count = 0
                samples_time_start = now

            # Update state snapshot
            self.state.accel_g = (accel_ax, accel_ay, accel_az)
            self.state.gyro = (gyro_x, gyro_y, gyro_z)
            self.state.gyro_rad_s = (round(gx_rad, 3), round(gy_rad, 3), round(gz_rad, 3))
            self.state.trigger_analog = trigger_val
            self.state.buttons = curr_buttons
            self.state.battery_pct = batt_level
            self.state.is_charging = is_charging
            self.state.last_update_ts = now

            if self.on_state_update is not None:
                self.on_state_update(self.state)

            # Periodic heartbeat (every 4s) to keep lightbar alive
            if now - last_out_refresh > 4.0:
                last_out_refresh = now
                with self._lock:
                    if self._handle and not self._stop_event.is_set():
                        # Carry the active rumble, or the keepalive would cut it short
                        hb_rumble = int(fb_state["last_applied_output"][3])
                        self._send_output_report(
                            self.led_r, self.led_g, self.led_b, rumble_small=hb_rumble, rumble_large=hb_rumble
                        )

    def _handle_button_press(self, btn: str) -> None:
        """Dispatches physical DualShock 4 button press callbacks and logs to session telemetry."""
        if self.on_button_press is not None:
            self.on_button_press(btn)

        # Suppress accidental palm/finger touchpad clicks from flooding session.log
        # while dancing in PS Move mode (touchpad is unmapped in ZCM2).
        if self._psmove_streaming and btn == "touchpad":
            return

        try:
            from sensor.session_logger import get_session_logger
            get_session_logger().log_controller_button(btn.upper(), coach_id=0, action="press")
        except Exception:
            pass


class DS4ImuAntiAliasFilter:
    """
    Continuous-time 1st-order anti-aliasing low-pass filter (fc = 35 Hz, tau ~= 4.55 ms)
    for 500+ Hz DualShock 4 MEMS IMU streams before 100 Hz PS Move ZCM2 sampling.

    Passes 0..15 Hz dance energy with >92% amplitude and <4.5 ms group delay while
    attenuating 100..250 Hz mechanical/wrist-tremor noise that would otherwise alias
    below the 50 Hz Nyquist frequency of the 100 Hz ZCM2 stream.
    """

    def __init__(self, cutoff_hz: float = 35.0) -> None:
        self.cutoff_hz = max(5.0, float(cutoff_hz))
        self.tau = 1.0 / (2.0 * math.pi * self.cutoff_hz)
        self._ax: float = 0.0
        self._ay: float = 0.0
        self._az: float = 0.0
        self._gx: float = 0.0
        self._gy: float = 0.0
        self._gz: float = 0.0
        self._initialized: bool = False
        self._last_ts: float = 0.0

    def reset(self) -> None:
        self._initialized = False
        self._last_ts = 0.0

    def update(
        self,
        accel_g: Tuple[float, float, float],
        gyro_rad_s: Tuple[float, float, float],
        now_s: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        ax, ay, az = float(accel_g[0]), float(accel_g[1]), float(accel_g[2])
        gx, gy, gz = float(gyro_rad_s[0]), float(gyro_rad_s[1]), float(gyro_rad_s[2])
        if not self._initialized or (now_s - self._last_ts) > 0.05 or now_s <= self._last_ts:
            self._ax, self._ay, self._az = ax, ay, az
            self._gx, self._gy, self._gz = gx, gy, gz
            self._initialized = True
            self._last_ts = now_s
            return (ax, ay, az), (gx, gy, gz)

        dt = max(0.0005, min(0.05, now_s - self._last_ts))
        self._last_ts = now_s
        alpha = dt / (self.tau + dt)
        inv = 1.0 - alpha
        self._ax = alpha * ax + inv * self._ax
        self._ay = alpha * ay + inv * self._ay
        self._az = alpha * az + inv * self._az
        self._gx = alpha * gx + inv * self._gx
        self._gy = alpha * gy + inv * self._gy
        self._gz = alpha * gz + inv * self._gz
        return (self._ax, self._ay, self._az), (self._gx, self._gy, self._gz)


_global_ds4_controller: Optional[DS4Controller] = None
_global_ds4_lock = threading.Lock()


def get_ds4_controller() -> DS4Controller:
    """Returns the process-wide singleton DS4Controller instance."""
    global _global_ds4_controller
    with _global_ds4_lock:
        if _global_ds4_controller is None:
            _global_ds4_controller = DS4Controller()
        return _global_ds4_controller
