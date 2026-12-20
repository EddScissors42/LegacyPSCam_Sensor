"""
Unit and live-COM tests for:
  1. Legacy20.dll / Legacy20_x64.dll C++ micro-stutter smoothing (rest deadzone,
     3-tick damped extrapolation, anatomical bone-length tether, soft re-convergence).
  2. Async pipeline Zero-Copy FrameBufferPool and ping-pong mask double-buffering.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class TestLegacy20CppSmoothing(unittest.TestCase):
    def test_legacy20_x64_rest_deadzone_bone_tether_and_soft_reconvergence_live(self):
        """
        Live 64-bit COM probe against tools/Legacy20_x64.dll verifying:
          - Rest deadzone: stationary pose with <0.04 m/s micro-jitter has zero drift on repeat ticks.
          - Fast arm move + repeat ticks: monotonic forward extrapolation with Elbow->Wrist bone
            length tethered within +/-10% of the raw bone length.
          - Reversal return after repeat ticks: 1st fresh frame applies soft re-convergence blend
            (preventing sharp backward energy snap) and converges cleanly on the next tick.
        """
        if os.name != "nt" or sys.maxsize <= 2**32:
            self.skipTest("64-bit Windows COM test")

        base_dir = Path(__file__).resolve().parent.parent
        dll_path = base_dir / "tools" / "Legacy20_x64.dll"
        self.assertTrue(dll_path.is_file(), f"Missing {dll_path}")

        probe = f"""
import ctypes, json, math, time, sys
sys.path.insert(0, r"{base_dir}")
from sensor.kinect_shared_memory import KinectBody25SharedMemory

def make_body(wrist_x, elbow_x=0.20, wrist_y=1.15, elbow_y=1.15):
    joints = [(0.0, 1.0, 2.0, 0.95) for _ in range(25)]
    joints[0] = (0.0, 1.00, 2.0, 0.95)   # SpineBase
    joints[1] = (0.0, 1.25, 2.0, 0.95)   # SpineMid
    joints[2] = (0.0, 1.50, 2.0, 0.95)   # Neck
    joints[3] = (0.0, 1.65, 2.0, 0.95)   # Head
    joints[8] = (0.18, 1.45, 2.0, 0.95)  # ShoulderRight
    joints[9] = (elbow_x, elbow_y, 2.0, 0.95)  # ElbowRight
    joints[10] = (wrist_x, wrist_y, 2.0, 0.95) # WristRight
    joints[11] = (wrist_x + 0.08, wrist_y, 2.0, 0.95) # HandRight
    joints[23] = (wrist_x + 0.14, wrist_y, 2.0, 0.95) # HandTipRight
    joints[24] = (wrist_x + 0.06, wrist_y + 0.05, 2.0, 0.95) # ThumbRight
    orient = [(0.0, 0.0, 0.0, 1.0) for _ in range(25)]
    return {{"joints": joints, "orientations": orient, "hand_left_state": 2, "hand_left_conf": 1, "hand_right_state": 2, "hand_right_conf": 1}}

def vcall(obj, idx, res, *args):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0]
    fn = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[idx]
    return ctypes.WINFUNCTYPE(res, ctypes.c_void_p, *args)(fn)

class Joint(ctypes.Structure):
    _fields_ = [('JointType', ctypes.c_int32), ('X', ctypes.c_float), ('Y', ctypes.c_float), ('Z', ctypes.c_float), ('TrackingState', ctypes.c_int32)]

b25 = KinectBody25SharedMemory()
dll = ctypes.WinDLL(r"{dll_path}")
dll.GetDefaultKinectSensor.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
dll.GetDefaultKinectSensor.restype = ctypes.c_long

s = ctypes.c_void_p()
assert dll.GetDefaultKinectSensor(ctypes.byref(s)) == 0 and s.value
assert vcall(s, 6, ctypes.c_long)(s) == 0  # Open

bfs = ctypes.c_void_p(); bfr = ctypes.c_void_p()
assert vcall(s, 12, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(s, ctypes.byref(bfs)) == 0
assert vcall(bfs, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfs, ctypes.byref(bfr)) == 0

def poll_next_joints():
    deadline = time.perf_counter() + 0.5
    while time.perf_counter() < deadline:
        bf = ctypes.c_void_p()
        hr = vcall(bfr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(bfr, ctypes.byref(bf))
        if hr == 0 and bf.value:
            bodies = (ctypes.c_void_p * 6)()
            assert vcall(bf, 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(bf, 6, bodies) == 0
            j_arr = (Joint * 25)()
            assert vcall(bodies[0], 3, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(Joint))(bodies[0], 25, j_arr) == 0
            out_j = [(float(j_arr[i].X), float(j_arr[i].Y), float(j_arr[i].Z)) for i in range(25)]
            for b in bodies:
                if b: vcall(b, 2, ctypes.c_ulong)(b)
            vcall(bf, 2, ctypes.c_ulong)(bf)
            return out_j
        time.sleep(0.004)
    raise RuntimeError("Timed out polling BodyFrame")

try:
    # Phase 1: Rest deadzone test (tiny 0.001 m jitter -> ~0.03 m/s < 0.08 m/s deadzone)
    b25.write_bodies([make_body(0.450)])
    j_r0 = poll_next_joints()
    b25.write_bodies([make_body(0.451)])
    j_r1 = poll_next_joints()
    # Now pause writes so DLL executes a repeat tick
    j_r_rep = poll_next_joints()
    rest_drift = abs(j_r_rep[10][0] - j_r1[10][0])

    # Phase 2: Fast right-arm sweep (+0.08 m in ~33ms -> ~2.4 m/s) + repeat ticks
    b25.write_bodies([make_body(0.45, elbow_x=0.20)])
    _ = poll_next_joints()
    b25.write_bodies([make_body(0.53, elbow_x=0.28)])
    j_m1 = poll_next_joints()
    # Freeze producer to trigger rep==0 and rep==1 repeat ticks
    j_rep0 = poll_next_joints()
    j_rep1 = poll_next_joints()

    raw_forearm = 0.25  # 0.53 - 0.28
    rep0_forearm = math.dist(j_rep0[9], j_rep0[10])
    rep1_forearm = math.dist(j_rep1[9], j_rep1[10])

    # Phase 3: Sharp direction reversal right after repeat ticks (wrist pulls back to 0.48)
    b25.write_bodies([make_body(0.48, elbow_x=0.23)])
    j_rev1 = poll_next_joints()
    b25.write_bodies([make_body(0.48, elbow_x=0.23)])
    j_rev2 = poll_next_joints()

    print(json.dumps({{
        "rest_drift": round(rest_drift, 6),
        "m1_wx": round(j_m1[10][0], 5),
        "rep0_wx": round(j_rep0[10][0], 5),
        "rep1_wx": round(j_rep1[10][0], 5),
        "raw_forearm": raw_forearm,
        "rep0_forearm": round(rep0_forearm, 5),
        "rep1_forearm": round(rep1_forearm, 5),
        "rev1_wx": round(j_rev1[10][0], 5),
        "rev2_wx": round(j_rev2[10][0], 5),
    }}))
finally:
    vcall(bfr, 2, ctypes.c_ulong)(bfr)
    vcall(bfs, 2, ctypes.c_ulong)(bfs)
    vcall(s, 7, ctypes.c_long)(s)
    vcall(s, 2, ctypes.c_ulong)(s)
    b25.close()
"""
        from tests._real_ipc import real_ipc_channels

        ipc_env = self.enterContext(real_ipc_channels(self))   # the DLL reads the real channel names
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=15, env=ipc_env)
        self.assertEqual(proc.returncode, 0, f"COM smoothing probe failed:\n{proc.stderr}\n{proc.stdout}")
        res = json.loads(proc.stdout.strip().splitlines()[-1])

        # 1. Rest deadzone guarantees zero drift on stationary micro-jitter
        self.assertLess(res["rest_drift"], 0.0005, f"Stationary wrist drifted on repeat tick: {res}")

        # 2. Repeat ticks extrapolate monotonically forward while keeping forearm tethered within +/-10%
        self.assertGreater(res["rep0_wx"], res["m1_wx"] + 0.010, f"rep0 must advance forward: {res}")
        self.assertGreater(res["rep1_wx"], res["rep0_wx"] + 0.003, f"rep1 must advance smoothly: {res}")
        self.assertGreaterEqual(res["rep0_forearm"], res["raw_forearm"] * 0.89)
        self.assertLessEqual(res["rep0_forearm"], res["raw_forearm"] * 1.11)
        self.assertGreaterEqual(res["rep1_forearm"], res["raw_forearm"] * 0.89)
        self.assertLessEqual(res["rep1_forearm"], res["raw_forearm"] * 1.11)

        # 3. Soft re-convergence on reversal: rev1 blends between 0.48 and rep1_wx (no instant snap!),
        #    then rev2 settles exactly onto 0.48.
        self.assertGreater(res["rev1_wx"], 0.485, f"Expected soft 1-tick re-convergence blend: {res}")
        self.assertLess(res["rev1_wx"], res["rep1_wx"], f"Expected movement toward 0.48: {res}")
        self.assertAlmostEqual(res["rev2_wx"], 0.48, delta=0.002)


class TestZeroCopyFrameBufferPool(unittest.TestCase):
    def test_frame_buffer_pool_zero_allocations_after_warmup(self):
        import numpy as np
        from skalitz.engine.async_pipeline import FrameBufferPool

        pool = FrameBufferPool(max_slots=4)
        held_prev = None
        for i in range(100):
            # Producer acquires a slot, fills it with unique byte marker
            slot = pool.acquire((480, 640, 3), np.uint8)
            slot.array.fill(i % 251)
            # Simulate 2 consumers retaining the same buffer (ImageWorker + Preview)
            img_ref = slot.retain()
            prev_ref = slot.retain()
            slot.release()  # Producer done

            # Previous preview buffer released before drawing new one
            if held_prev is not None:
                held_prev.release()
            held_prev = prev_ref

            # ImageWorker finishes and verifies uncorrupted bytes
            self.assertEqual(int(img_ref.array[0, 0, 0]), i % 251)
            img_ref.release()

        if held_prev is not None:
            held_prev.release()

        allocs, reuses = pool.get_stats()
        self.assertLessEqual(allocs, 3, f"Pool should stabilize at <= 3 slots, got {allocs}")
        self.assertGreaterEqual(reuses, 97, f"Expected >= 97 zero-copy reuses, got {reuses}")

    def test_async_bridge_image_worker_releases_managed_buffers_on_drop_and_complete(self):
        import threading
        import time
        import numpy as np
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker, FrameBufferPool

        gate = threading.Event()
        started_first = threading.Event()
        written_vals = []

        class SlowBridge:
            def write_image_only(self, frame_bgr, mask, **kwargs):
                val = int(frame_bgr[0, 0, 0]) if frame_bgr is not None else -1
                written_vals.append(val)
                if not started_first.is_set():
                    started_first.set()
                    gate.wait(timeout=2.0)

        pool = FrameBufferPool(max_slots=4)
        worker = AsyncBridgeImageWorker(SlowBridge())
        worker.start()
        try:
            s1 = pool.acquire((60, 80, 3), np.uint8)
            s1.array.fill(11)
            worker.submit(s1.array, None, tracked=True, tracked_mask=1, managed_frame=s1)
            s1.release()
            self.assertTrue(started_first.wait(timeout=1.5))

            # Submit s2 then overwrite with s3 while s1 is blocked -> s2 becomes dropped_stale and MUST release!
            s2 = pool.acquire((60, 80, 3), np.uint8)
            s2.array.fill(22)
            worker.submit(s2.array, None, tracked=True, tracked_mask=1, managed_frame=s2)
            s2.release()

            s3 = pool.acquire((60, 80, 3), np.uint8)
            s3.array.fill(33)
            worker.submit(s3.array, None, tracked=True, tracked_mask=1, managed_frame=s3)
            s3.release()

            self.assertEqual(s2.refcount, 0, "Dropped stale managed buffer must be released immediately!")
            self.assertEqual(worker.dropped_stale, 1)

            gate.set()
            deadline = time.time() + 2.0
            while time.time() < deadline and (s1.refcount > 0 or s3.refcount > 0):
                time.sleep(0.01)

            self.assertEqual(s1.refcount, 0)
            self.assertEqual(s3.refcount, 0)
            self.assertEqual(written_vals, [11, 33])
        finally:
            gate.set()
            worker.stop()

    def test_async_mask_ping_pong_double_buffer_alternates_cleanly(self):
        import threading
        import numpy as np
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker
        from skalitz.engine.player_slot import PlayerFrame, PlayerSlotState

        mask_ptrs = []
        done_ev = threading.Event()

        class CaptureBridge:
            def write_image_only(self, frame_bgr, mask, **kwargs):
                if mask is not None:
                    mask_ptrs.append(mask.__array_interface__["data"][0])
                done_ev.set()

        worker = AsyncBridgeImageWorker(CaptureBridge())
        worker.start()
        try:
            slot = PlayerSlotState(slot_index=0)
            for fill_val in (1, 1, 1, 1):
                done_ev.clear()
                pf = PlayerFrame(slot_index=0, tracked=True, center_z=2.0)
                pf.body_mask = np.full((240, 320), fill_val * 255, dtype=np.uint8)
                job = (slot, pf, None)
                worker.submit(None, None, tracked=True, tracked_mask=1, skip_bgra=True, mask_jobs=[job])
                self.assertTrue(done_ev.wait(timeout=1.5))

            self.assertEqual(len(mask_ptrs), 4)
            # Ping-pong double buffer: consecutive frames alternate between exactly 2 pre-allocated buffers!
            self.assertNotEqual(mask_ptrs[0], mask_ptrs[1])
            self.assertEqual(mask_ptrs[0], mask_ptrs[2])
            self.assertEqual(mask_ptrs[1], mask_ptrs[3])
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
