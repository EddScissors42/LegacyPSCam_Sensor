"""
Opt-in to the real shared-memory channel names for tests that load tools/Legacy20*.dll.

The DLLs have the channel names compiled in, so these tests cannot use the suite's test namespace
(sensor/ipc_names.py). They are skipped when a real channel already exists, which means the app or a game
with the DLL loaded is using it: writing there would feed a fake body to the game, and their data would break
the test.
"""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager
from typing import Dict, Iterator

from sensor.ipc_names import IPC_NAMESPACE_ENV
from sensor.kinect_shared_memory import (
    BODY25_SHARED_NAME,
    COACHX_SHARED_NAME,
    IMAGE_SHARED_NAME,
    MULTI_IMAGE_SHARED_NAME,
    MULTI_SHARED_NAME,
    SHARED_NAME,
)

REAL_CHANNELS = (
    BODY25_SHARED_NAME, SHARED_NAME, MULTI_SHARED_NAME, IMAGE_SHARED_NAME, MULTI_IMAGE_SHARED_NAME, COACHX_SHARED_NAME,
)
_FILE_MAP_READ = 0x0004


def real_channel_in_use() -> str:
    """Name of a real channel that already exists in this session, or "" if none does."""
    if os.name != "nt":
        return ""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenFileMappingW.restype = ctypes.c_void_p
    k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    for name in REAL_CHANNELS:
        handle = k32.OpenFileMappingW(_FILE_MAP_READ, 0, name)
        if handle:
            k32.CloseHandle(handle)
            return name
    return ""


@contextmanager
def real_ipc_channels(testcase) -> Iterator[Dict[str, str]]:
    """
    Runs the block on the real channel names and yields an environment for subprocesses that does the same.
    Skips the test if the app or a game is using the real channels.
    """
    busy = real_channel_in_use()
    if busy:
        testcase.skipTest(f"{busy} is in use (the app or a game is running): close them to run this DLL test")
    previous = os.environ.pop(IPC_NAMESPACE_ENV, None)
    try:
        yield {k: v for k, v in os.environ.items() if k != IPC_NAMESPACE_ENV}
    finally:
        if previous is not None:
            os.environ[IPC_NAMESPACE_ENV] = previous
