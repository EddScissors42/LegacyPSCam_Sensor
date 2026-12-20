"""
tools/Legacy20_x64.dll must stop serving a body and a silhouette once the app stops writing.

If the app crashed, was killed or hung while the game ran, the mapping stayed open and the DLL kept
delivering the last pose as Tracked forever (a frozen dancer in game). The DLL now watches the
sequence number of each channel and reports untracked after 1.5 s without a change.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent

PROBE = r"""
import ctypes, json, sys, time
dll = ctypes.WinDLL(sys.argv[1])
dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
dll.GetDefaultKinectSensor.restype = ctypes.c_long
def vcall(obj, idx, res, *args):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0]
    fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[idx]
    return ctypes.WINFUNCTYPE(res, ctypes.c_void_p, *args)(fn)
P = ctypes.POINTER(ctypes.c_void_p)
s = ctypes.c_void_p()
assert dll.GetDefaultKinectSensor(ctypes.byref(s)) == 0
assert vcall(s, 6, ctypes.c_long)(s) == 0
bfs = ctypes.c_void_p(); bfr = ctypes.c_void_p()
assert vcall(s, 12, ctypes.c_long, P)(s, ctypes.byref(bfs)) == 0
assert vcall(bfs, 8, ctypes.c_long, P)(bfs, ctypes.byref(bfr)) == 0
bifs = ctypes.c_void_p(); bifr = ctypes.c_void_p()
assert vcall(s, 13, ctypes.c_long, P)(s, ctypes.byref(bifs)) == 0
assert vcall(bifs, 7, ctypes.c_long, P)(bifs, ctypes.byref(bifr)) == 0
print("READY", flush=True)
t0 = time.monotonic(); out = []
while time.monotonic() - t0 < float(sys.argv[2]):
    time.sleep(0.05)
    tracked = None; player_px = None
    bf = ctypes.c_void_p()
    if vcall(bfr, 6, ctypes.c_long, P)(bfr, ctypes.byref(bf)) == 0:
        bodies = (ctypes.c_void_p * 6)()
        vcall(bf, 3, ctypes.c_long, ctypes.c_uint32, P)(bf, 6, bodies)
        flag = ctypes.c_ubyte(0)
        vcall(bodies[0], 15, ctypes.c_long, ctypes.POINTER(ctypes.c_ubyte))(bodies[0], ctypes.byref(flag))
        tracked = bool(flag.value)
        for b in bodies:
            if b: vcall(b, 2, ctypes.c_ulong)(b)
        vcall(bf, 2, ctypes.c_ulong)(bf)
    bif = ctypes.c_void_p()
    if vcall(bifr, 6, ctypes.c_long, P)(bifr, ctypes.byref(bif)) == 0:
        cap = ctypes.c_uint32(0); ptr = ctypes.c_void_p()
        vcall(bif, 4, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32), P)(bif, ctypes.byref(cap), ctypes.byref(ptr))
        data = ctypes.string_at(ptr, cap.value)
        player_px = cap.value - data.count(255)
        vcall(bif, 2, ctypes.c_ulong)(bif)
    out.append((round(time.monotonic() - t0, 3), tracked, player_px))
assert vcall(s, 7, ctypes.c_long)(s) == 0
print(json.dumps(out))
"""


class TestDllWriterLiveness(unittest.TestCase):
    def test_body_and_silhouette_drop_when_the_app_stops_writing(self):
        if os.name != "nt" or struct.calcsize("P") != 8:
            self.skipTest("64-bit Windows required to load tools/Legacy20_x64.dll")
        from sensor.kinect_shared_memory import (
            KinectBody25SharedMemory,
            KinectImageSharedMemory,
            expand_joints20_to_body25,
        )
        from tests._real_ipc import real_ipc_channels

        ipc_env = self.enterContext(real_ipc_channels(self))   # the DLL reads the real channel names
        b25 = KinectBody25SharedMemory()
        img = KinectImageSharedMemory()
        self.addCleanup(img.close)
        self.addCleanup(b25.close)
        body = expand_joints20_to_body25([(0.0, 1.0, 2.0, 0.95)] * 20)
        frame = np.full((480, 640, 3), 90, np.uint8)
        mask = np.zeros((240, 320), np.uint8)
        mask[60:200, 120:200] = 255

        writing = threading.Event()
        writing.set()
        done = threading.Event()

        def writer():
            while not done.is_set():
                if writing.is_set():
                    b25.write_bodies([body, None], tracked=True)
                    img.write_image_and_mask(frame, mask, tracked=True)
                time.sleep(1 / 30)

        th = threading.Thread(target=writer, daemon=True)
        th.start()
        self.addCleanup(th.join, 2.0)
        self.addCleanup(done.set)

        dll_path = ROOT_DIR / "tools" / "Legacy20_x64.dll"
        proc = subprocess.Popen(
            [sys.executable, "-c", PROBE, str(dll_path), "4.5"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ipc_env,
        )
        self.assertEqual(proc.stdout.readline().strip(), "READY", proc.stderr.read() if proc.poll() is not None else "")
        t_ready = time.monotonic()
        time.sleep(1.2)
        writing.clear()                      # the "app" freezes: the mapping stays open, seq stops changing
        t_stop = time.monotonic() - t_ready
        out, err = proc.communicate(timeout=20)
        self.assertEqual(proc.returncode, 0, err)
        samples = json.loads(out.strip().splitlines()[-1])

        live = [s for s in samples if 0.3 < s[0] < t_stop - 0.1]
        frozen_window = [s for s in samples if t_stop + 0.2 < s[0] < t_stop + 1.2]
        stale = [s for s in samples if s[0] > t_stop + 2.0]
        self.assertTrue(live and stale, samples)
        self.assertTrue(all(s[1] for s in live), f"body not tracked while the app writes: {live}")
        self.assertTrue(all(s[2] and s[2] > 0 for s in live), f"no silhouette while the app writes: {live}")
        # A brief hold right after the last write is expected (normal frame gaps must not drop the dancer)
        self.assertTrue(all(s[1] for s in frozen_window), f"dropped too early: {frozen_window}")
        self.assertTrue(all(s[1] is False for s in stale), f"frozen body still Tracked: {stale}")
        self.assertTrue(all(s[2] == 0 for s in stale), f"frozen silhouette still shown: {stale}")


if __name__ == "__main__":
    unittest.main()
