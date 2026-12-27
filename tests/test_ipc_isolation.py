"""
Tests run on their own copies of the shared-memory channels, so the suite can run next to the app or the game,
and the Kinect emulator never attaches to a running game from a test (sensor/ipc_names.py).
"""
from __future__ import annotations

import os
import threading
import unittest
from unittest import mock

from sensor.ipc_names import IPC_NAMESPACE_ENV, ipc_name
from sensor.kinect_shared_memory import BODY25_SHARED_NAME, KinectBody25SharedMemory
from sensor.psmove_shared_memory import PSMoveSharedMemory, get_psmove_slot_name


class TestIpcIsolation(unittest.TestCase):
    def test_suite_runs_under_a_test_namespace(self):
        self.assertTrue(os.environ.get(IPC_NAMESPACE_ENV))

    def test_real_names_are_unchanged_without_a_namespace(self):
        with mock.patch.dict(os.environ, {IPC_NAMESPACE_ENV: ""}):
            self.assertEqual(ipc_name(BODY25_SHARED_NAME), r"Local\LegacyWebcamKinectBody25")
            self.assertEqual(ipc_name(get_psmove_slot_name(1)), "Local\\LegacyPSMoveState_1")
        with mock.patch.dict(os.environ, {IPC_NAMESPACE_ENV: "T42"}):
            self.assertEqual(ipc_name(BODY25_SHARED_NAME), r"Local\LegacyWebcamKinectBody25_T42")

    @unittest.skipUnless(os.name == "nt", "Windows named shared memory")
    def test_channels_open_the_test_copy(self):
        from tests._real_ipc import real_channel_in_use

        busy_before = real_channel_in_use()
        b25 = KinectBody25SharedMemory()
        move = PSMoveSharedMemory()
        try:
            self.assertTrue(b25.is_connected)
            self.assertEqual(b25.tagname, BODY25_SHARED_NAME)   # the contract name is kept for display
            self.assertEqual(real_channel_in_use(), busy_before)  # no real channel was created
        finally:
            b25.close()
            move.close()

    def test_emulator_never_looks_for_a_game_under_a_test_namespace(self):
        from sensor.ipc_names import ipc_namespace
        from sensor.kinect_emulator import KinectEmulatorDaemon

        daemon = KinectEmulatorDaemon()
        daemon.enabled = True
        reached = threading.Event()

        def _spy_namespace():
            # The monitor loop asks for the namespace right where it decides whether to look for a game
            reached.set()
            return ipc_namespace()

        with mock.patch.object(daemon, "_scan_for_game_processes", return_value=[]) as scan, \
                mock.patch("sensor.kinect_emulator.ipc_namespace", side_effect=_spy_namespace):
            daemon.start()
            try:
                if daemon.available:
                    self.assertTrue(reached.wait(3.0), "the monitor loop never reached the attach decision")
            finally:
                daemon.stop()
        scan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
