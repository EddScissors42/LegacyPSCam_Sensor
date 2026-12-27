"""
Overlapped I/O of the virtual PS Move in tools/legacymove_src/legacymove.cpp, x86 and x64.

The game reads the virtual Move through hooked ReadFile / GetOverlappedResult / CancelIoEx / CloseHandle,
which must behave like a real HID handle. The hooks patch the import table of the process EXE, so the test
compiles the DLL sources (with a private channel name, never the real `Local\\LegacyPSMoveState`) and the host
program tests/native/legacymove_harness.cpp with ziglang, the toolchain of tools/build_dlls.py, and runs
one scenario per process.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "tools" / "legacymove_src"
HARNESS_SRC = Path(__file__).resolve().parent / "native" / "legacymove_harness.cpp"

ERROR_IO_PENDING = 997
ERROR_IO_INCOMPLETE = 996
ERROR_OPERATION_ABORTED = 995
ERROR_DEVICE_NOT_CONNECTED = 1167
ERROR_INVALID_USER_BUFFER = 1784
MAX_PENDING_READS = 16
REPORT_LEN = 49


def _toolchain_missing() -> str:
    if os.name != "nt":
        return "Windows required (the DLL hooks Win32 file I/O)"
    if importlib.util.find_spec("ziglang") is None:
        return "ziglang (the DLL toolchain of tools/build_dlls.py) is not installed"
    return ""


def _zig(*args: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ziglang", *args], capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"zig {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")


class _LegacyMoveOverlappedIo:
    ZIG_TARGET = ""
    _tmp: Path
    _dll: Path
    _exe: Path
    _shm_name = ""

    @classmethod
    def setUpClass(cls) -> None:
        missing = _toolchain_missing()
        if missing:
            raise unittest.SkipTest(missing)
        cls._tmp = Path(tempfile.mkdtemp(prefix="legacymove_io_"))
        tag = os.environ.get("LEGACYPSCAM_IPC_NAMESPACE", "").strip() or "Test"
        cls._shm_name = f"Local\\LegacyPSMoveState_{tag}_lmio{os.getpid()}_{cls.ZIG_TARGET.split('-')[0]}"
        wrapper = cls._tmp / "legacymove_test.cpp"
        src = (SRC_DIR / "legacymove.cpp").as_posix()
        wide = cls._shm_name.replace("\\", "\\\\")
        wrapper.write_text(
            f'#define LEGACYMOVE_SHM_BASE_NAME L"{wide}"\n#include "{src}"\n', encoding="utf-8",
        )
        common = ["-target", cls.ZIG_TARGET, "-O2", "-fno-exceptions", "-fno-rtti"]
        cls._dll = cls._tmp / "LegacyMoveTest.dll"
        cls._exe = cls._tmp / "legacymove_harness.exe"
        try:
            _zig("c++", *common, "-shared", str(wrapper), str(SRC_DIR / "legacymove.def"),
                 "-o", str(cls._dll), "-lwinmm")
            _zig("c++", *common, str(HARNESS_SRC), "-o", str(cls._exe))
        except Exception:
            shutil.rmtree(cls._tmp, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def run_scenario(self, scenario: str) -> Dict[str, int]:
        env = dict(os.environ, LM_TEST_SHM=self._shm_name)
        proc = subprocess.run(
            [str(self._exe), str(self._dll), scenario],
            capture_output=True, text=True, timeout=60, env=env,
        )
        out: Dict[str, int] = {}
        for line in proc.stdout.splitlines():
            key, sep, val = line.strip().partition("=")
            if sep:
                out[key] = int(val)
        self.assertEqual(proc.returncode, 0, f"{scenario}: rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        self.assertGreater(out.get("hook_count", 0), 0, f"IAT hooks not installed: {out}")
        self.assertEqual(out.get("open_ok"), 1, f"virtual Move not opened: {out}")
        self.assertEqual(out.get("done"), 1, out)
        return out

    def assert_delivered(self, out: Dict[str, int], name: str) -> None:
        self.assertEqual(out[f"{name}_signaled"], 1, f"{name} never completed: {out}")
        self.assertEqual(out[f"{name}_completed"], 1, f"{name} OVERLAPPED still pending: {out}")
        self.assertEqual(out[f"{name}_gor"], 1, f"{name} failed: {out}")
        self.assertEqual(out[f"{name}_bytes"], REPORT_LEN, f"{name} delivered no report: {out}")
        self.assertEqual(out[f"{name}_report_id"], 0x01, f"{name} buffer not filled: {out}")

    def assert_aborted(self, out: Dict[str, int], name: str) -> None:
        self.assertEqual(out[f"{name}_signaled"], 1, f"{name} never completed: {out}")
        self.assertEqual(out[f"{name}_completed"], 1, f"{name} OVERLAPPED still pending: {out}")
        self.assertEqual(out[f"{name}_gor"], 0, out)
        self.assertEqual(out[f"{name}_gor_err"], ERROR_OPERATION_ABORTED, out)

    def test_single_overlapped_loop_is_paced_at_100_hz(self) -> None:
        out = self.run_scenario("single")
        self.assertEqual(out["single_good"], 20, out)
        # 1 report at once, then one every 10 ms
        self.assertGreaterEqual(out["single_ms"], 150, out)

    def test_two_pending_reads_both_complete_in_order(self) -> None:
        # The second pending read used to replace the first, which then never completed
        out = self.run_scenario("concurrent")
        self.assertEqual(out["r1_issue_ret"], 1, out)
        self.assertEqual(out["r2_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["r3_issue_err"], ERROR_IO_PENDING, out)
        for name in ("r1", "r2", "r3"):
            self.assert_delivered(out, name)
        self.assertEqual(out["r2_seq4"], (out["r1_seq4"] + 1) & 0x0F, f"reports out of order: {out}")
        self.assertEqual(out["r3_seq4"], (out["r2_seq4"] + 1) & 0x0F, f"reports out of order: {out}")

    def test_cancel_all_aborts_every_pending_read(self) -> None:
        out = self.run_scenario("cancel_all")
        self.assertEqual(out["cancel_ret"], 1, out)
        self.assert_aborted(out, "r2")
        self.assert_aborted(out, "r3")

    def test_cancel_one_leaves_the_other_read_pending(self) -> None:
        out = self.run_scenario("cancel_one")
        self.assertEqual(out["cancel_ret"], 1, out)
        self.assert_aborted(out, "r3")
        self.assert_delivered(out, "r2")

    def test_wait_without_event_waits_on_the_file_handle(self) -> None:
        # GetOverlappedResult(bWait=TRUE) with hEvent == NULL used to return ERROR_IO_INCOMPLETE at once
        out = self.run_scenario("null_event_gor")
        self.assertEqual(out["r1_issue_ret"], 1, out)
        self.assertEqual(out["r2_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["r2_gor"], 1, f"bWait=TRUE did not wait: {out}")
        self.assertEqual(out["r2_bytes"], REPORT_LEN, out)
        self.assertEqual(out["r2_report_id"], 0x01, out)

    def test_file_handle_is_signaled_when_an_eventless_read_completes(self) -> None:
        out = self.run_scenario("null_event_handle")
        self.assertEqual(out["r2_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["handle_signaled"], 1, f"file handle never signaled: {out}")
        self.assertEqual(out["r2_completed"], 1, out)
        self.assertEqual(out["r2_report_id"], 0x01, out)

    def test_close_aborts_every_pending_read(self) -> None:
        out = self.run_scenario("close_pending")
        self.assertEqual(out["close_ret"], 1, out)
        self.assert_aborted(out, "r2")
        self.assert_aborted(out, "r3")

    def test_reissued_pending_read_completes_once_into_the_new_buffer(self) -> None:
        # Issuing a still-pending OVERLAPPED again replaces its first request instead of queueing it twice
        out = self.run_scenario("reissue")
        self.assertEqual(out["r1_issue_ret"], 1, out)
        self.assertEqual(out["r2_first_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["r2_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["r3_issue_err"], ERROR_IO_PENDING, out)
        self.assert_delivered(out, "r2")
        self.assert_delivered(out, "r3")
        self.assertEqual(out["old_buf_touched"], 0, f"replaced request still filled its buffer: {out}")
        self.assertEqual(out["r2_completed_again"], 0, f"reissued read completed twice: {out}")
        self.assertEqual(out["r2_seq4"], (out["r1_seq4"] + 1) & 0x0F, f"reports out of order: {out}")
        self.assertEqual(out["r3_seq4"], (out["r2_seq4"] + 1) & 0x0F, f"reports out of order: {out}")

    def test_device_lost_fails_every_pending_read(self) -> None:
        # PSM1 active = 0 while reads are pending: each completes with ERROR_DEVICE_NOT_CONNECTED
        out = self.run_scenario("device_lost")
        self.assertEqual(out["r2_issue_err"], ERROR_IO_PENDING, out)
        self.assertEqual(out["r3_issue_err"], ERROR_IO_PENDING, out)
        for name in ("r2", "r3"):
            self.assertEqual(out[f"{name}_signaled"], 1, f"{name} never completed: {out}")
            self.assertEqual(out[f"{name}_completed"], 1, f"{name} OVERLAPPED still pending: {out}")
            self.assertEqual(out[f"{name}_gor"], 0, out)
            self.assertEqual(out[f"{name}_gor_err"], ERROR_DEVICE_NOT_CONNECTED, out)
            self.assertEqual(out[f"{name}_bytes"], 0, out)

    def test_seventeenth_pending_read_is_refused(self) -> None:
        out = self.run_scenario("queue_full")
        self.assertEqual(out["r0_issue_ret"], 1, out)
        self.assertEqual(out["completed_early"], 0, f"no conclusive attempt: {out}")
        self.assertEqual(out["pending_ok"], MAX_PENDING_READS, out)
        self.assertEqual(out["r17_issue_ret"], 0, f"17th pending read accepted: {out}")
        self.assertEqual(out["r17_issue_err"], ERROR_INVALID_USER_BUFFER, out)


class TestLegacyMoveOverlappedIoX64(_LegacyMoveOverlappedIo, unittest.TestCase):
    ZIG_TARGET = "x86_64-windows-gnu"


class TestLegacyMoveOverlappedIoX86(_LegacyMoveOverlappedIo, unittest.TestCase):
    ZIG_TARGET = "x86-windows-gnu"


if __name__ == "__main__":
    unittest.main()
