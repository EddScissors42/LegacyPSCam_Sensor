"""
Names of the Windows shared-memory channels as they are actually opened.

The channel constants (`Local\\LegacyWebcamKinect*`, `Local\\LegacyPSMoveState`) are the binary contract with
`tools/Legacy20*.dll` and `tools/LegacyMove*.dll`, which have them compiled in. In normal use they are opened
unchanged. When `LEGACYPSCAM_IPC_NAMESPACE` is set (the test suite does this), every channel gets that suffix,
so tests never write into the channels of a running app or game.

Every channel is opened through `open_shared_channel()`:
- Windows: `mmap.mmap(-1, size, tagname=...)`, a named mapping the game-side DLLs open by name.
- Other platforms (macOS): there are no named mappings, so each channel is a file
  `<channel without "Local\\">.bin` in `platform_support.ipc_dir()`, mapped MAP_SHARED. This is the
  `filemap` transport of tools/macos_test_kit: a helper inside the game's Wine maps the same files.
"""
from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path

IPC_NAMESPACE_ENV = "LEGACYPSCAM_IPC_NAMESPACE"


def ipc_namespace() -> str:
    """The active test namespace, or "" in normal use."""
    return os.environ.get(IPC_NAMESPACE_ENV, "").strip()


def ipc_name(name: str) -> str:
    """The name to open for a channel: unchanged in normal use, suffixed under a test namespace."""
    ns = ipc_namespace()
    return f"{name}_{ns}" if ns else name


def channel_file_name(name: str) -> str:
    """File of a channel in the file-backed transport (same rule as tools/macos_test_kit)."""
    return ipc_name(name).replace("Local\\", "").replace("\\", "_") + ".bin"


def channel_file_path(name: str) -> Path:
    from sensor.platform_support import ipc_dir

    return ipc_dir() / channel_file_name(name)


def _create_for_every_level(full_name: str, size: int):
    """
    Creates the section with read/write access for the signed-in user at the usual level. Created by an app running as
    administrator with the default rights, a game running normally could only read it, and the virtual PS Move (which
    writes its lights and rumble) stayed invisible. None when it cannot be created here.
    """
    try:
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _Attributes(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("descriptor", ctypes.c_void_p), ("inherit", ctypes.c_int32)]

        convert = advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW
        convert.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        k32.CreateFileMappingW.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p
        ]
        k32.CreateFileMappingW.restype = ctypes.c_void_p
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        sd = ctypes.c_void_p()
        if not convert("D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;IU)S:(ML;;NW;;;ME)", 1, ctypes.byref(sd), None):
            return None
        try:
            attrs = _Attributes(ctypes.sizeof(_Attributes), sd, 0)
            page_readwrite = 0x04
            return k32.CreateFileMappingW(
                ctypes.c_void_p(-1), ctypes.byref(attrs), page_readwrite, 0, int(size), full_name
            )
        finally:
            k32.LocalFree(sd)
    except Exception:
        return None


def _close_handle(handle) -> None:
    if handle:
        ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(handle))


def open_shared_channel(name: str, size: int) -> mmap.mmap:
    """Opens (creating if needed) the shared-memory channel `name` of `size` bytes for read/write."""
    from sensor.platform_support import CAPABILITIES

    if CAPABILITIES.named_shared_memory:
        first = _create_for_every_level(ipc_name(name), size)
        try:
            return mmap.mmap(-1, size, tagname=ipc_name(name))
        finally:
            _close_handle(first)
    path = channel_file_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if os.fstat(f.fileno()).st_size < size:
            f.truncate(size)
        # mmap keeps its own duplicate of the descriptor, so the file can be closed here.
        return mmap.mmap(f.fileno(), size, access=mmap.ACCESS_WRITE)
