"""
Finds one camera in the lists OpenCV indexes, and reads the Windows camera privacy switches.

OpenCV opens a camera by its position in the backend's own list. Media Foundation and DirectShow order their
lists differently, and neither has to match the SetupAPI list the app shows, so the same number can be another
camera in each. Names and device paths are only read here: no camera is ever opened.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, byref, c_long, c_ubyte, c_ulong, c_ushort, c_void_p, c_wchar_p
from typing import Collection, NamedTuple, Optional, Sequence


class CameraDevice(NamedTuple):
    name: str
    key: str  # PnP instance id in device-path form ("usb#vid_046d&pid_0825#..."); "" for a software-only camera


def device_key(path_or_id: str) -> str:
    """The same key for an instance id (USB\\VID_..\\1) and for any of its interface paths (\\\\?\\usb#vid_..#1#{guid})."""
    text = str(path_or_id or "").strip().lower()
    if text.startswith(("\\\\?\\", "\\\\.\\")):
        # Only the last "#{guid}" is the interface: some instance ids have a {guid} of their own (Iriun)
        text = text[4:].rsplit("#{", 1)[0]
    return text.replace("\\", "#")


def find_camera_index(
    target: CameraDevice, listed: Sequence[CameraDevice], other_keys: Collection[str] = ()
) -> Optional[int]:
    """
    Position of `target` in a backend's list, or None when that backend does not have it. The name decides only
    when no device matches: a webcam moved to another USB port comes back with a new instance id.
    `other_keys` are the other cameras already known, so a second webcam of the same model is never taken for it.
    """
    if target.key:
        for i, dev in enumerate(listed):
            if dev.key == target.key:
                return i
    name = target.name.strip().casefold()
    for i, dev in enumerate(listed):
        if name and dev.name.strip().casefold() == name and dev.key not in other_keys:
            return i
    return None


# ----------------------------------------------------------------------------------------------------
# Minimal COM access
# ----------------------------------------------------------------------------------------------------
_S_OK = 0
_COINIT_APARTMENTTHREADED = 2  # the same mode OpenCV asks for on this thread right after
_VT_BSTR = 8


class _GUID(ctypes.Structure):
    _fields_ = [("a", c_ulong), ("b", c_ushort), ("c", c_ushort), ("d", c_ubyte * 8)]


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                ("val", c_void_p), ("val2", c_void_p)]


def _guid(text: str) -> _GUID:
    import uuid
    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


def _call(obj, slot: int, types: tuple, *args) -> int:
    """Calls method number `slot` of a COM object and returns its HRESULT."""
    table = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
    return ctypes.WINFUNCTYPE(c_long, c_void_p, *types)(table[slot])(obj, *args)


def _release(obj) -> None:
    if obj:
        _call(obj, 2, ())


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"{what} failed (0x{hr & 0xFFFFFFFF:08X})")


def _load_ole32():
    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes = [c_void_p, c_ulong]
    ole32.CoInitializeEx.restype = c_long
    ole32.CoCreateInstance.argtypes = [POINTER(_GUID), c_void_p, c_ulong, POINTER(_GUID), POINTER(c_void_p)]
    ole32.CoCreateInstance.restype = c_long
    ole32.CoTaskMemFree.argtypes = [c_void_p]
    ole32.CoTaskMemFree.restype = None
    return ole32


class _ComThread:
    """COM for the calling thread, given back on exit. A thread already in the other mode is used as it is."""

    def __init__(self, ole32) -> None:
        self._ole32 = ole32

    def __enter__(self):
        self._owned = self._ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED) >= 0
        return self

    def __exit__(self, *_exc) -> None:
        if self._owned:
            self._ole32.CoUninitialize()


def _read_dshow_moniker(moniker, oleaut32) -> CameraDevice:
    """Name and path from the moniker's property bag (BindToStorage): the camera filter is never created."""
    bag, props = c_void_p(), {}
    try:
        if _call(moniker, 9, (c_void_p, c_void_p, POINTER(_GUID), POINTER(c_void_p)), None, None,
                 byref(_guid("55272A00-42CB-11CE-8135-00AA004BB851")), byref(bag)) >= 0:
            for key in ("FriendlyName", "DevicePath"):
                value = _VARIANT()
                if _call(bag, 3, (c_wchar_p, POINTER(_VARIANT), c_void_p), key, byref(value), None) >= 0:
                    if value.vt == _VT_BSTR and value.val:
                        props[key] = ctypes.wstring_at(value.val)
                    oleaut32.VariantClear(byref(value))
    finally:
        _release(bag)
    return CameraDevice(" ".join(props.get("FriendlyName", "").split()), device_key(props.get("DevicePath", "")))


def _dshow_devices() -> list[CameraDevice]:
    ole32, oleaut32 = _load_ole32(), ctypes.WinDLL("oleaut32")
    oleaut32.VariantClear.argtypes = [POINTER(_VARIANT)]
    out: list[CameraDevice] = []
    with _ComThread(ole32):
        factory, monikers = c_void_p(), c_void_p()
        try:
            _check(ole32.CoCreateInstance(byref(_guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")), None, 1,
                                          byref(_guid("29840822-5B84-11D0-BD3B-00A0C911CE86")), byref(factory)),
                   "CoCreateInstance(SystemDeviceEnum)")
            hr = _call(factory, 3, (POINTER(_GUID), POINTER(c_void_p), c_ulong),
                       byref(_guid("860BB310-5D01-11D0-BD3B-00A0C911CE86")), byref(monikers), 0)
            _check(hr, "CreateClassEnumerator")
            while hr == _S_OK:  # S_FALSE: no camera at all
                moniker, got = c_void_p(), c_ulong()
                if _call(monikers, 3, (c_ulong, POINTER(c_void_p), POINTER(c_ulong)),
                         1, byref(moniker), byref(got)) != _S_OK:
                    break
                try:
                    out.append(_read_dshow_moniker(moniker, oleaut32))
                finally:
                    _release(moniker)
        finally:
            _release(monikers)
            _release(factory)
    return out


def _msmf_string(source, key: _GUID, ole32) -> str:
    text, length = c_void_p(), c_ulong()
    if _call(source, 13, (POINTER(_GUID), POINTER(c_void_p), POINTER(c_ulong)),
             byref(key), byref(text), byref(length)) < 0 or not text:
        return ""
    try:
        return ctypes.wstring_at(text)
    finally:
        ole32.CoTaskMemFree(text)


def _msmf_devices() -> list[CameraDevice]:
    ole32, mfplat, mf = _load_ole32(), ctypes.WinDLL("mfplat"), ctypes.WinDLL("mf")
    mfplat.MFStartup.argtypes = [c_ulong, c_ulong]
    mfplat.MFStartup.restype = c_long
    mfplat.MFCreateAttributes.argtypes = [POINTER(c_void_p), c_ulong]
    mfplat.MFCreateAttributes.restype = c_long
    mf.MFEnumDeviceSources.argtypes = [c_void_p, POINTER(POINTER(c_void_p)), POINTER(c_ulong)]
    mf.MFEnumDeviceSources.restype = c_long
    name_key = _guid("60D0E559-52F8-4FA2-BBCE-ACDB34A8EC01")
    link_key = _guid("58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F")
    out: list[CameraDevice] = []
    with _ComThread(ole32):
        _check(mfplat.MFStartup(0x00020070, 1), "MFStartup")
        attrs, sources, count = c_void_p(), POINTER(c_void_p)(), c_ulong()
        try:
            _check(mfplat.MFCreateAttributes(byref(attrs), 1), "MFCreateAttributes")
            _check(_call(attrs, 24, (POINTER(_GUID), POINTER(_GUID)),
                         byref(_guid("C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3")),
                         byref(_guid("8AC3587A-4AE7-42D8-99E0-0A6013EEF90F"))), "SetGUID")
            _check(mf.MFEnumDeviceSources(attrs, byref(sources), byref(count)), "MFEnumDeviceSources")
            for i in range(count.value):
                source = c_void_p(sources[i])
                try:
                    out.append(CameraDevice(" ".join(_msmf_string(source, name_key, ole32).split()),
                                            device_key(_msmf_string(source, link_key, ole32))))
                finally:
                    _release(source)
        finally:
            if sources:
                ole32.CoTaskMemFree(ctypes.cast(sources, c_void_p))
            _release(attrs)
            mfplat.MFShutdown()
    return out


def list_backend_cameras(backend: str) -> Optional[list[CameraDevice]]:
    """
    Cameras of OpenCV's "MSMF" or "DSHOW" backend, in the order it indexes them. None when the list cannot be
    read. DirectShow takes about half a second, so never call this on the UI thread.
    """
    if os.name != "nt":
        return None
    try:
        return _msmf_devices() if backend == "MSMF" else _dshow_devices()
    except (OSError, AttributeError, ValueError):
        return None


# ----------------------------------------------------------------------------------------------------
# Privacy switches
# ----------------------------------------------------------------------------------------------------
_CONSENT_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"


def camera_privacy_block() -> str:
    """
    The switch in Settings > Privacy & security > Camera that keeps desktop programs away from every camera, or
    "" when none of them is off.
    """
    if os.name != "nt":
        return ""
    import winreg

    def denied(hive, key: str) -> bool:
        try:
            with winreg.OpenKey(hive, key) as handle:
                return str(winreg.QueryValueEx(handle, "Value")[0]).strip().lower() == "deny"
        except OSError:
            return False

    hives = (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER)
    if denied(hives[0], _CONSENT_KEY):
        return "Camera access"
    if denied(hives[1], _CONSENT_KEY):
        return "Let apps access your camera"
    if any(denied(hive, _CONSENT_KEY + r"\NonPackaged") for hive in hives):
        return "Let desktop apps access your camera"
    return ""
