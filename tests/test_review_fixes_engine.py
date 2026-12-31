"""Engine, silhouette, gesture and game hook: defects found in the review of 2026-12-30."""
from __future__ import annotations

import math
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from sensor.psmove_shared_memory import PSMoveSharedMemory
from skalitz.engine.async_pipeline import AsyncBridgeImageWorker, AsyncGPUCameraWorker
from skalitz.engine.player_slot import PlayerSlotState
from skalitz.kinematics.arm_surgery import WristOpticalFlowTracker
from skalitz.kinematics.calibration import CameraSpaceYTracker, SkeletonCalibrator
from skalitz.kinematics.confidence_hold import JointConfidenceHold
from skalitz.kinematics.durango_body25 import build_durango_body25
from skalitz.overlay import hook_problem_text
from skalitz.vision.gesture_detector import ArmRaiseGestureDetector
from skalitz.vision.person_lock import DancerIdentityLock


def _lm(x, y, z=0.0, v=0.95):
    return SimpleNamespace(x=x, y=y, z=z, visibility=v, presence=v)


def _raw(lean_deg: float = 0.0, ankles: float = 0.95, seated: bool = False, k: float = 1.0):
    """Raw (camera frame) Kinect-25 body, y growing downward, leaning `lean_deg` towards the camera from the hips."""
    s, c = math.sin(math.radians(lean_deg)), math.cos(math.radians(lean_deg))
    j = [(0.0, 0.0, 0.0, 0.95)] * 25
    def up(h, x=0.0):
        return (k * x, -k * h * c, -k * h * s, 0.95)
    j[1], j[20], j[2], j[3] = up(0.25), up(0.50), up(0.56), up(0.70)
    j[4], j[8] = up(0.50, -0.19), up(0.50, 0.19)
    for base, x in ((12, -0.1), (16, 0.1)):
        j[base] = (k * x, 0.0, 0.0, 0.95)
        j[base + 1] = (k * x, k * (0.05 if seated else 0.42), k * (-0.40 if seated else 0.0), ankles)
        j[base + 2] = (k * x, k * (0.45 if seated else 0.84), k * (-0.40 if seated else 0.0), ankles)
        j[base + 3] = (k * x, k * (0.48 if seated else 0.88), k * (-0.50 if seated else -0.1), ankles)
    return j


class TestCalibration(unittest.TestCase):
    def test_tilt_learned_from_a_leaning_torso_is_corrected(self):
        cal = SkeletonCalibrator(1.75)
        for _ in range(45):
            cal.observe_camera_pitch(_raw(20.0, ankles=0.1))
        wrong = cal.camera_pitch_rad
        self.assertGreater(abs(wrong), math.radians(8.0))
        for _ in range(30 * 120):
            cal.observe_camera_pitch(_raw(0.0, ankles=0.1))
        self.assertLess(abs(cal.camera_pitch_rad), math.radians(1.0))
        # a 6 s bow in the middle of a song barely moves it
        for _ in range(30 * 6):
            cal.observe_camera_pitch(_raw(20.0, ankles=0.1))
        self.assertLess(abs(cal.camera_pitch_rad), math.radians(1.5))

    def test_size_of_a_seated_body_does_not_shake(self):
        rng = np.random.default_rng(1)
        cal, scales = SkeletonCalibrator(1.75), []
        for _ in range(200):
            j = [(x + rng.normal(0, 0.006), y + rng.normal(0, 0.006), z + rng.normal(0, 0.012), c) for x, y, z, c in _raw(seated=True)]
            if cal.needs_calibration(True):
                cal.calibrate(j, legs_visible=True)
            scales.append(cal.scale)
        self.assertLess(np.abs(np.diff(scales[70:])).max(), 1e-9)
        self.assertLess(np.abs(np.diff(scales[10:])).max(), 0.01)
        cal.calibrate(_raw(), legs_visible=True)
        self.assertEqual(cal.calibration_tier, "full_body")

    def test_stepping_back_is_not_a_jump(self):
        y = CameraSpaceYTracker({})
        def norm(d, t):
            k = 2.4 / d
            bob = 0.01 * math.sin(2 * math.pi * 2.0 * t)
            n = [_lm(0.5, 0.5)] * 33
            for ids, h in (((11, 12), -0.45), ((23, 24), -0.16), ((25, 26), 0.08), ((27, 28), 0.30)):
                for i, x in zip(ids, (0.44, 0.56), strict=True):
                    n[i] = _lm(0.5 + (x - 0.5) * k, 0.55 + h * k + (bob if h < 0.3 else 0.0))
            return n
        floor = 0.55 + 0.30
        for i in range(90):
            y.update(norm(2.4, i / 30), floor_y_norm=floor, dt=1 / 30, room_z_m=2.4)
        lifted = []
        for i in range(120):
            y.update(norm(3.0, i / 30), floor_y_norm=floor, dt=1 / 30, room_z_m=3.0)
            lifted.append(y._air_s > y.MAX_AIR_S)
        self.assertTrue(all(lifted[35:]))


class TestArms(unittest.TestCase):
    def test_flow_does_not_hold_corrected_arms_on_the_wrong_side(self):
        rng = np.random.default_rng(7)
        img = rng.integers(20, 235, size=(240, 320, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0)

        def frame(swapped):
            lms = [_lm(0.5, 0.3)] * 33
            lms[11], lms[12] = _lm(0.60, 0.35), _lm(0.40, 0.35)
            l_w, r_w = _lm(0.70, 0.60), _lm(0.30, 0.60)
            lms[15], lms[16] = (r_w, l_w) if swapped else (l_w, r_w)
            j = [(0.0, 0.9, 2.0, 0.95)] * 25
            j[4], j[8] = (-0.19, 1.40, 2.0, 0.95), (0.19, 1.40, 2.0, 0.95)
            left = [(-0.27, 1.16, 2.0, 0.9), (-0.38, 0.95, 2.0, 0.9), (-0.40, 0.88, 2.0, 0.9)]
            right = [(-x, y, z, c) for x, y, z, c in left]
            j[5:8], j[9:12] = (right, left) if swapped else (left, right)
            return lms, j

        flow = WristOpticalFlowTracker()
        for _ in range(3):
            flow.refine(img, *frame(True))
        for _ in range(5):
            out = flow.refine(img, *frame(False))
            self.assertLess(out[6][0], out[10][0])

    def test_hands_follow_the_arms_that_changed_side(self):
        j = [(0.0, 1.0, 2.0, 0.9)] * 25
        j[0], j[20], j[4], j[8] = (0, 0.9, 2, .9), (0, 1.4, 2, .9), (-.19, 1.4, 2, .9), (.19, 1.4, 2, .9)
        j[5], j[6], j[7] = (-.45, 1.4, 2, .9), (-.70, 1.4, 2, .9), (-.78, 1.4, 2, .9)      # left arm out
        j[9], j[10], j[11] = (.22, 1.65, 2, .9), (.22, 1.90, 2, .9), (.22, 1.98, 2, .9)    # right arm up
        world, norm = [_lm(0.0, 0.0)] * 33, [_lm(0.5, 0.5)] * 33
        def hand(ids, wrist, d):
            for i, r in zip(ids, (0.0, 0.10, 0.09, 0.07), strict=True):
                world[i] = _lm(wrist[0] + d[0] * r, wrist[1] + d[1] * r)
        # network frame: x and y negated; its labels are exchanged
        hand((16, 20, 18, 22), (.70, -.5), (1.0, 0.0))    # labelled right: the hand that points out to the left
        hand((15, 19, 17, 21), (-.22, -1.0), (0.0, -1.0))  # labelled left: the raised hand
        good = build_durango_body25(j, world_lm=world, norm_lm=norm, hands_swapped=True)["joints"]
        self.assertLess(good[21][0], j[7][0] - 0.05)      # left tip further out
        self.assertGreater(good[23][1], j[11][1] + 0.05)  # right tip further up


class TestSlot(unittest.TestCase):
    def test_a_guessed_leg_keeps_its_state_on_every_kind_of_tick(self):
        hold = JointConfidenceHold()
        seen = [_lm(0.5, 0.5, v=0.05)] * 33
        j = [(0.0, 0.0, 2.0, 0.9)] * 25
        j[13] = (0.0, 0.0, 2.0, 0.40)
        for _ in range(30):
            shown = hold.apply(j, 1 / 30, seen, guessed={13: 0.05})[13][3]
        self.assertAlmostEqual(shown, 0.35)
        self.assertAlmostEqual(hold.peek(j)[13][3], shown)
        self.assertAlmostEqual(hold.apply(j, 1 / 30, guessed={13: 0.05})[13][3], shown)

    def test_a_dancer_long_gone_leaves_an_empty_room(self):
        slot = PlayerSlotState(0, cfg={})
        slot.person_lock.identity.is_locked = True
        for _ in range(30 * 5):
            slot.handle_missing(1 / 30, 640, 480)
        self.assertTrue(slot.is_currently_tracked)
        for _ in range(30 * 2):
            slot.handle_missing(1 / 30, 640, 480)
        self.assertFalse(slot.is_currently_tracked)
        self.assertTrue(slot.person_lock.identity.is_locked)  # and is still known when back


class TestIdentityLock(unittest.TestCase):
    def test_somebody_in_another_shirt_never_enters_the_wider_radius(self):
        for fps in (30, 60):
            lock = DancerIdentityLock({})
            red, blue = np.zeros((240, 320, 3), np.uint8), np.zeros((240, 320, 3), np.uint8)
            red[:], blue[:] = (30, 30, 200), (200, 60, 30)
            def body(cx):
                n = [_lm(cx, 0.3)] * 33
                n[11], n[12], n[23], n[24] = _lm(cx + .08, .30), _lm(cx - .08, .30), _lm(cx + .06, .60), _lm(cx - .06, .60)
                n[27], n[28] = _lm(cx + .05, .95), _lm(cx - .05, .95)
                return n
            for _ in range(10):
                self.assertTrue(lock.validate_candidate(red, body(0.30), dt=1 / fps))
            taken = next(i for i in range(200) if lock.validate_candidate(blue, body(0.68), dt=1 / fps))
            self.assertGreaterEqual(taken / fps, 0.58, fps)   # 10 pictures in, the radius used to reach them
            lock.reset()
            for _ in range(10):
                lock.validate_candidate(red, body(0.30), dt=1 / fps)
            self.assertFalse(lock.validate_candidate(blue, body(0.62), dt=1 / fps))


class TestGesture(unittest.TestCase):
    def _run(self, seconds, up):
        det = ArmRaiseGestureDetector(enabled=True, hold_seconds=2.0, cooldown_seconds=2.5, dispatch_keystroke=False)
        det._is_legacy_2018_focused = lambda *a, **k: True
        down = [(200, 200, 0.9)] * 25
        down[3], down[7], down[11] = (200, 120, 0.9), (170, 260, 0.9), (230, 260, 0.9)
        raised = list(down)
        raised[11] = (230, 60, 0.95)
        with mock.patch("builtins.print"):
            return [i / 30 for i in range(int(30 * seconds)) if det.update_multi([raised if up(i) else down], now=100 + i / 30)["triggered"]]

    def test_one_enter_per_raise(self):
        self.assertEqual(len(self._run(15, lambda i: True)), 1)
        self.assertEqual(len(self._run(15, lambda i: i % 240 < 120)), 2)

    def test_a_lost_frame_does_not_restart_the_hold(self):
        hits = self._run(4, lambda i: i % 45 != 44)
        self.assertEqual(len(hits), 1)
        self.assertLess(hits[0], 2.3)


class TestWorkers(unittest.TestCase):
    def test_gpu_camera_worker_accepts_its_full_rate(self):
        w = AsyncGPUCameraWorker.__new__(AsyncGPUCameraWorker)
        import threading
        w._cond, w._running, w._next_due, w._pending = threading.Condition(), True, 0.0, None
        rng, img, n = np.random.default_rng(2), np.zeros((4, 4, 3), np.uint8), 0
        with mock.patch.object(AsyncGPUCameraWorker, "active_cap_hz", 30, create=True), \
                mock.patch("skalitz.engine.async_pipeline.time") as clock:
            for i in range(300):
                clock.perf_counter.return_value = 50 + i / 30 + rng.normal(0, 0.001)
                n += w.submit(i, img)
            self.assertGreater(n, 285)
            fast = 0
            for i in range(600):
                clock.perf_counter.return_value = 70 + i / 60
                fast += w.submit(i, img)
        self.assertLess(fast, 320)

    def test_silhouette_process_comes_back_a_few_times(self):
        class Proc:
            made = 0
            def __init__(self, max_slots=2):
                Proc.made += 1
                self.max_slots, self._failed, self.started = max_slots, False, False
            def start_async(self):
                self.started = True
        import threading
        w = AsyncBridgeImageWorker.__new__(AsyncBridgeImageWorker)
        w._cond, w._running, w._sil_revivals_left, w._sil_failed_ts, w._sil_proc = threading.Condition(), True, 3, None, Proc()
        with mock.patch("skalitz.engine.async_pipeline.time") as clock:
            for i in range(400):
                clock.perf_counter.return_value = float(i)
                w._sil_proc._failed = True
                w._revive_silhouette()
        self.assertEqual(Proc.made, 4)
        self.assertTrue(w._sil_proc.started)


class TestGameHook(unittest.TestCase):
    def test_every_blocking_code_has_a_text(self):
        for code in ("DLL_MISSING", "DLL_64_MISSING", "PSMOVE_DLL_MISSING", "PSMOVE_LOADLIB_NULL", "LOADLIB_RETURNED_NULL_64"):
            self.assertEqual(hook_problem_text(code), "Check Antivirus/AV!")
        self.assertEqual(hook_problem_text("ACCESS_DENIED_ARCH"), "Run as Administrator!")
        self.assertEqual(hook_problem_text("NO_KINECT20_IAT"), "")
        self.assertEqual(hook_problem_text(None), "")

    def test_rumble_ends_with_the_game(self):
        shm = PSMoveSharedMemory(f"Local\\LegacyReview{time.time_ns()}")
        try:
            shm.write_feedback_for_test(True, (1, 2, 3), rumble=200, game_pid=77, fb_seq=8)
            shm.clear_feedback(78)
            self.assertEqual(shm.read_feedback()["rumble"], 200)
            shm.clear_feedback(77)
            fb = shm.read_feedback()
            self.assertEqual((fb["rumble"], fb["game_connected"], fb["fb_seq"]), (0, False, 10))
        finally:
            shm.close()


if __name__ == "__main__":
    unittest.main()
