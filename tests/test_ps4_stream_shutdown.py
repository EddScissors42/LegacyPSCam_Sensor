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



class _FailingDevice:
    """open() always fails (camera on a USB 2 port, driver trouble...)."""

    def __init__(self):
        self.is_open = False
        self.h_file = None
        self.opens = 0

    def open(self, w, h, fps):
        self.opens += 1
        return False

    def close(self):
        self.is_open = False


class TestPs4ReconnectAndDiagnostics(unittest.TestCase):
    def test_failing_restarts_back_off_instead_of_retrying_every_half_second(self):
        backend = PS4CameraBackend(auto_reconnect=True)
        dev = _FailingDevice()
        backend.usb_dev = dev
        backend.running = True
        waits = []

        def _record_wait(seconds):
            # Stands in for the real wait: records it, and ends the loop after the 3rd failed attempt
            waits.append(seconds)
            if len(waits) >= 3:
                backend.running = False

        with mock.patch("sensor.ps4_backend.frame_streamer.ps4_log"), \
                mock.patch.object(backend, "_sleep_while_running", _record_wait):
            backend._iso_stream_loop()
        # Each failed open waits twice as long (0.8 + 1.6 + 3.2 s), where the old fixed 0.5 s retry made 7 attempts
        self.assertEqual(waits, [0.8, 1.6, 3.2])
        self.assertEqual(dev.opens, 3)
        self.assertEqual(backend.reconnect_failures, 3)
        delays = []
        for n in range(8):
            backend.reconnect_failures = n
            delays.append(backend._reconnect_delay_s())
        self.assertEqual(delays[:4], [0.4, 0.8, 1.6, 3.2])
        self.assertEqual(delays[-1], PS4CameraBackend.RECONNECT_MAX_S)

    def test_backoff_wait_ends_as_soon_as_the_backend_stops(self):
        backend = PS4CameraBackend(auto_reconnect=True)
        backend.running = False
        t0 = time.monotonic()
        backend._sleep_while_running(5.0)
        self.assertLess(time.monotonic() - t0, 0.15)

        backend.running = True
        stopper = threading.Timer(0.05, lambda: setattr(backend, "running", False))
        stopper.start()
        try:
            t0 = time.monotonic()
            backend._sleep_while_running(5.0)
            self.assertLess(time.monotonic() - t0, 1.0)
        finally:
            stopper.cancel()

    def test_a_restart_that_streams_resets_the_backoff(self):
        backend = PS4CameraBackend(auto_reconnect=True)
        backend.reconnect_failures = 6
        dev = _SlowOpenDevice()
        dev.release_open.set()
        backend.usb_dev = dev
        backend.running = True

        def one_streaming_session(self):
            self._frame_seq += 1
            self.running = False   # end the loop after this session

        with mock.patch.object(PS4CameraBackend, "_run_single_session", one_streaming_session), \
             mock.patch("sensor.ps4_backend.frame_streamer.ps4_log"):
            backend._iso_stream_loop()
        self.assertEqual(backend.reconnect_failures, 6)   # loop ended by stop: counter untouched
        backend.running = True
        backend.reconnect_failures = 6
        calls = {"n": 0}

        def stream_then_stop(self):
            calls["n"] += 1
            self._frame_seq += 1
            if calls["n"] >= 2:
                self.running = False

        with mock.patch.object(PS4CameraBackend, "_run_single_session", stream_then_stop), \
             mock.patch.object(PS4CameraBackend, "_sleep_while_running", lambda self, s: None), \
             mock.patch("sensor.ps4_backend.frame_streamer.ps4_log"):
            backend._iso_stream_loop()
        self.assertEqual(backend.reconnect_failures, 0)

    def test_backend_messages_reach_session_log(self):
        from sensor.ps4_backend.diag import ps4_log

        logger = mock.MagicMock()
        with mock.patch("sensor.session_logger.get_session_logger", return_value=logger), \
             mock.patch("builtins.print"):
            ps4_log("ERROR", "[PS4-USB] CreateFileW failed (err=5)")
            ps4_log("WARN", "[PS4-STREAM] timeout", key="isoch_timeout")
        logger.log_event.assert_called_once_with("ERROR", "PS4-CAMERA", "[PS4-USB] CreateFileW failed (err=5)")
        logger.log_throttled.assert_called_once()
        self.assertEqual(logger.log_throttled.call_args[0][0], "ps4:isoch_timeout")


if __name__ == "__main__":
    unittest.main()
