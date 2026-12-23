"""
Platform markers for the unittest modules.

Most of the suite runs on every platform (CI runs it on Windows and macOS). A test that exercises a
Windows-only API (WinUSB, HID, Media Foundation / DirectShow, PowerShell, DLL injection, the Windows
firewall) is marked `@windows_only("why")`, so on other systems it is reported as skipped with that reason
instead of failing. Prefer making code testable on every platform; use the marker only for real Windows APIs.
"""
from __future__ import annotations

import sys
import unittest

IS_WINDOWS = sys.platform == "win32"


def windows_only(reason: str):
    """Skips the test (or class) outside Windows, with `reason` in the report."""
    return unittest.skipUnless(IS_WINDOWS, f"Windows-only: {reason}")
