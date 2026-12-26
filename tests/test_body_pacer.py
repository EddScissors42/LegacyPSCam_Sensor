import os
import random
import struct
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensor.kinect_shared_memory import Body25Pacer  # noqa: E402

TICK = 1.0 / 30.0


def _body(x: float, conf: float = 2.0) -> dict:
    return {
        "joints": [(x + 0.01 * j, 1.0, 2.0, conf) for j in range(25)],
        "orientations": [(0.0, 0.0, 0.0, 1.0)] * 25,
        "lean": (0.0, 0.0),
    }


class _NullWriter:
    def write_bodies(self, *a, **k):
        return True


def _feed(pacer: Body25Pacer, n: int, speed: float = 1.0, seed: int = 7, mask_at=None):
    """Poses captured every 33.3 ms (x moves `speed` m/s) that finish 17-51 ms apart, as in the recording."""
    rnd = random.Random(seed)
    last = -1.0
    out = []
    for k in range(n):
        cap = k * TICK
        # one pipeline, so poses land in capture order, each 13-47 ms after its capture
        a = max(cap + 0.030 + rnd.uniform(-0.017, 0.017), last + 0.002)
        last = a
        mask = 1 if (mask_at is None or k < mask_at) else 3
        slots = [_body(speed * cap)] + [None] * 5
        if mask == 3:
            slots[1] = _body(5.0)
        out.append((a, slots, mask))
    return out


def _dll_view(events, pacer=None, t_from=1.0, t_to=None):
    """What the DLL's exact 30 Hz tick reads: the latest written pose (direct writes, or the pacer's 5 ms output)."""
    t_to = t_to if t_to is not None else events[-1][0]
    xs = []
    if pacer is None:
        i = 0
        latest = None
        t = t_from
        while t < t_to:
            while i < len(events) and events[i][0] <= t:
                latest = events[i][1]
                i += 1
            xs.append(latest[0]["joints"][0][0])
            t += TICK
        return xs
    i = 0
    t = 0.0
    latest = None
    next_dll = t_from
    while t < t_to:
        while i < len(events) and events[i][0] <= t:
            pacer.push(events[i][1], events[i][2], 0.9, None, now=events[i][0])
            i += 1
        s = pacer.sample(t - pacer.delay_s)
        if s is not None:
            latest = s[1]
        if t >= next_dll and latest is not None:
            xs.append(latest[0]["joints"][0][0])
            next_dll += TICK
        t += Body25Pacer.TICK_S
    return xs


class TestBody25Pacer(unittest.TestCase):
    def test_direct_writes_stall_and_jolt_on_the_dll_tick(self):
        steps = [b - a for a, b in zip(_dll_view(_feed(None, 240)), _dll_view(_feed(None, 240))[1:], strict=False)]
        self.assertGreater(sum(1 for s in steps if abs(s) < 1e-9) / len(steps), 0.05)

    def test_paced_output_moves_evenly_on_the_dll_tick(self):
        pacer = Body25Pacer(_NullWriter())
        xs = _dll_view(_feed(pacer, 240), pacer)
        steps = [b - a for a, b in zip(xs, xs[1:], strict=False)]
        self.assertTrue(steps)
        repeats = sum(1 for s in steps if abs(s) < 1e-9) / len(steps)
        self.assertLess(repeats, 0.01)
        mean = sum(steps) / len(steps)
        self.assertAlmostEqual(mean, TICK, delta=0.004)
        spread = (sum((s - mean) ** 2 for s in steps) / len(steps)) ** 0.5
        self.assertLess(spread / mean, 0.25)

    def test_delay_stays_small(self):
        pacer = Body25Pacer(_NullWriter())
        _dll_view(_feed(pacer, 240), pacer)
        self.assertGreater(pacer.delay_s, 0.0)
        self.assertLess(pacer.delay_s, 0.045)

    def test_tracked_set_change_is_not_blended(self):
        pacer = Body25Pacer(_NullWriter())
        events = _feed(pacer, 120, mask_at=60)
        t = 0.0
        i = 0
        while t < events[-1][0]:
            while i < len(events) and events[i][0] <= t:
                pacer.push(events[i][1], events[i][2], 0.9, None, now=events[i][0])
                i += 1
            s = pacer.sample(t - pacer.delay_s)
            if s is not None:
                _, slots, mask, _, _ = s
                if mask == 1:
                    self.assertIsNone(slots[1])
                else:
                    self.assertEqual(slots[1]["joints"][0][0], 5.0)
            t += Body25Pacer.TICK_S

    def test_orientations_stay_unit(self):
        pacer = Body25Pacer(_NullWriter())
        a = _body(0.0)
        b = _body(0.1)
        b["orientations"] = [(0.0, 0.0, -0.7071068, -0.7071068)] * 25
        pacer.push([a] + [None] * 5, 1, 0.9, None, now=10.0)
        pacer.push([b] + [None] * 5, 1, 0.9, None, now=10.0 + TICK)
        s = pacer.sample(pacer._frames[0][0] + 0.5 * (pacer._frames[1][0] - pacer._frames[0][0]))
        q = s[1][0]["orientations"][3]
        self.assertAlmostEqual(sum(c * c for c in q), 1.0, places=6)
        self.assertAlmostEqual(s[1][0]["joints"][0][0], 0.05, places=6)


class TestBridgePacing(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("LEGACYPSCAM_IPC_NAMESPACE", f"T{os.getpid()}")
        from sensor.kinect_shared_memory import KinectBridge

        self.bridge = KinectBridge()

    def tearDown(self):
        self.bridge.close()

    def _read_x(self):
        mm = self.bridge.body25.mm
        mm.seek(0)
        buf = mm.read(32 + 16)
        seq, mask = struct.unpack_from("<II", buf, 8)
        return seq, mask, struct.unpack_from("<f", buf, 32)[0]

    def test_bridge_publishes_through_pacer_and_write_empty_stops_it(self):
        if not self.bridge.body25.is_connected:
            self.skipTest("shared memory unavailable")
        self.bridge.set_pose_pacing(True)
        joints = [[(0.0, 1.0, 2.0, 2.0)] * 25]
        t0 = time.perf_counter()
        seqs = set()
        k = 0
        while time.perf_counter() - t0 < 0.5:
            body = _body(0.5 * k * TICK)
            self.bridge.write_pose_only(joints, tracked_mask=1, players_body25=[body])
            k += 1
            time.sleep(TICK)
            seqs.add(self._read_x()[0])
        seq, mask, x = self._read_x()
        self.assertEqual(mask, 1)
        self.assertGreater(len(seqs), 5)
        self.assertLess(x, 0.5 * k * TICK + 1e-6)
        self.bridge.write_empty()
        self.assertFalse(self.bridge._pacing)
        self.assertEqual(self._read_x()[1], 0)

    def test_pacing_defaults_on_in_config_and_session_sets_it(self):
        from sensor.config_manager import DEFAULT_CONFIG
        import inspect
        from sensor import tracking_session

        self.assertIs(DEFAULT_CONFIG["body_output_pacing"], True)
        self.assertIn('bridge.set_pose_pacing(bool(config.get("body_output_pacing", True)))', inspect.getsource(tracking_session))
        self.assertFalse(self.bridge._pacing)


if __name__ == "__main__":
    unittest.main()
