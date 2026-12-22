"""
Tests for the single-instance guard (two copies of Legacy PSCam Sensor are forbidden) and the tray
menu colors. The guard runs across real processes under a private IPC namespace, so it never touches
a copy the user has open.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_CHILD = """
import sys
sys.path.insert(0, {root!r})
from sensor import single_instance as si
action = sys.argv[1]
if action == "enforce":
    print("ALLOWED" if si.enforce_single_instance(wait_s=0.0, show_message=False) else "REFUSED")
elif action == "signal":
    print("SIGNALLED" if si.signal_running_instance() else "NOBODY")
"""


@unittest.skipUnless(sys.platform == "win32", "Windows named mutex")
class TestSingleInstance(unittest.TestCase):
    def setUp(self):
        from sensor import single_instance as si

        self.si = si
        self.ns = f"single_{uuid.uuid4().hex[:8]}"
        self._old_ns = os.environ.get("LEGACYPSCAM_IPC_NAMESPACE")
        os.environ["LEGACYPSCAM_IPC_NAMESPACE"] = self.ns
        si.release_single_instance()

    def tearDown(self):
        self.si.release_single_instance()
        if self._old_ns is None:
            os.environ.pop("LEGACYPSCAM_IPC_NAMESPACE", None)
        else:
            os.environ["LEGACYPSCAM_IPC_NAMESPACE"] = self._old_ns

    def _child(self, action: str) -> str:
        env = dict(os.environ, LEGACYPSCAM_IPC_NAMESPACE=self.ns, PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.run(
            [sys.executable, "-c", _CHILD.format(root=str(PROJECT_ROOT)), action],
            capture_output=True, text=True, timeout=60, env=env,
        )
        return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr

    def test_second_copy_is_refused_while_the_first_runs(self):
        self.assertTrue(self.si.acquire_single_instance(wait_s=0.0))
        self.assertEqual(self._child("enforce"), "REFUSED")

    def test_copy_may_start_once_the_first_is_gone(self):
        self.assertTrue(self.si.acquire_single_instance(wait_s=0.0))
        self.si.release_single_instance()
        self.assertEqual(self._child("enforce"), "ALLOWED")

    def test_refused_copy_brings_the_running_one_to_the_front(self):
        self.assertTrue(self.si.acquire_single_instance(wait_s=0.0))
        woke = threading.Event()
        self.assertTrue(self.si.start_activation_listener(woke.set))
        self.assertEqual(self._child("signal"), "SIGNALLED")
        self.assertTrue(woke.wait(5.0))

    def test_signal_with_no_copy_running_reaches_nobody(self):
        self.assertEqual(self._child("signal"), "NOBODY")

    def test_main_checks_before_starting_the_logger(self):
        src = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
        self.assertIn("enforce_single_instance()", src)
        self.assertLess(src.index("enforce_single_instance()"), src.index("logger.initialize()"))


class TestTrayMenuColors(unittest.TestCase):
    def test_tray_menu_has_explicit_black_text_on_white(self):
        from ui.tray import TRAY_MENU_QSS

        self.assertIn("color: #000000", TRAY_MENU_QSS)
        self.assertIn("background-color: #ffffff", TRAY_MENU_QSS)


if __name__ == "__main__":
    unittest.main()
