"""
Stopping the PS4 Camera while the stream thread is still inside a slow open() (firmware upload or
re-enumeration can take ~20 s) must not leave the WinUSB handle open: WinUSB is exclusive, so the
next session could not open the camera until the app restarted.
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from sensor.ps4_backend.frame_streamer import PS4CameraBackend


class _SlowOpenDevice:
    """Stands in for PS4UsbDevice: open() blocks until released, close() is counted."""

    def __init__(self):
        self.release_open = threading.Event()
        self.entered_open = threading.Event()
        self.is_open = False
        self.h_file = None
        self.closes = 0

    def open(self, w, h, fps):
        self.entered_open.set()
        self.release_open.wait(10)
        self.is_open = True
        return True

    def close(self):
        self.closes += 1
        self.is_open = False


class TestPs4StreamShutdown(unittest.TestCase):
    def test_handle_closed_when_open_finishes_after_stop_gave_up(self):
        backend = PS4CameraBackend(auto_reconnect=True)
        dev = _SlowOpenDevice()
        backend.usb_dev = dev
        backend.running = True
        with mock.patch.object(PS4CameraBackend, "_run_single_session", lambda self: time.sleep(0.01)):
            backend.thread = threading.Thread(target=backend._iso_stream_loop, daemon=True)
            th = backend.thread
            th.start()
            self.assertTrue(dev.entered_open.wait(2))
            backend.stop()                         # waits 2.5 s, then gives up: the thread is still in open()
            closes_after_stop = dev.closes
            self.assertEqual(closes_after_stop, 0)  # stop() must not close under a running open()
            dev.release_open.set()                 # the slow open() finally succeeds
            th.join(3)
        self.assertFalse(th.is_alive())
        self.assertFalse(dev.is_open, "WinUSB handle left open after stop()")
        self.assertEqual(dev.closes, 1)

    def test_old_thread_never_closes_a_newer_session_device(self):
        backend = PS4CameraBackend(auto_reconnect=True)
        dev = _SlowOpenDevice()
        backend.usb_dev = dev
        backend.running = False
        backend.thread = threading.Thread(target=lambda: None)   # a newer start() owns the device
        backend._iso_stream_loop()                                 # an old loop exiting late
        self.assertEqual(dev.closes, 0)


if __name__ == "__main__":
    unittest.main()
