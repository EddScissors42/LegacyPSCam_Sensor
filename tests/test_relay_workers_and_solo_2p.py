"""
Unit tests for the MediaPipe relay changes:
  1. N relay workers (`relay_worker_count`, ring buffers sized to the workers, `AsyncPoseWorker` FIFO of N).
  2. 2P with one dancer in view takes the fast 1-pose relay path; the second-player probe
     (num_poses=2 on its own thread) switches to the full 2P path when someone joins.
  3. Fixed "auto" inference width (no adaptive ladder).
  4. 2P with both dancers apart pipelines the two crops of consecutive frames over crop lanes.
"""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import unittest
from unittest import mock

import numpy as np

from sensor.tracking_session import relay_worker_count
from skalitz.engine.async_pipeline import AsyncBridgeImageWorker, AsyncPoseWorker
from skalitz.engine.tracker import LEFT_SHOULDER, RIGHT_SHOULDER, SkalitzTracker

REPO = Path(__file__).resolve().parents[1]


def _dancer(cx: float, vis: float = 0.95, h: float = 0.75):
    lms = [SimpleNamespace(x=cx, y=0.15 + h * i / 32.0, z=0.0, visibility=vis, presence=vis) for i in range(33)]
    lms[LEFT_SHOULDER] = SimpleNamespace(x=cx + 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    lms[RIGHT_SHOULDER] = SimpleNamespace(x=cx - 0.06, y=0.35, z=0.0, visibility=vis, presence=vis)
    return SimpleNamespace(norm_landmarks=lms, world_landmarks=lms, segmentation_mask=None)


class _RelayBackend:
    name = "mock_relay_n"

    def __init__(self, workers: int = 3, probe_result=None) -> None:
        self.relay_worker_count = workers
        self.relay_ids = []
        self.full_frame_calls = 0
        self.probe_calls = 0
        self.probe_result = probe_result if probe_result is not None else []

    def detect_video(self, image_rgb, timestamp_ms):
        self.full_frame_calls += 1
        return []

    def submit_video_relay(self, image_rgb, timestamp_ms):
        self.relay_ids.append(id(image_rgb))
        fut: Future = Future()
        fut.set_result(([], 10.0))
        return fut

    def submit_second_player_probe(self, image_rgb, timestamp_ms):
        self.probe_calls += 1
        fut: Future = Future()
        fut.set_result(list(self.probe_result))
        return fut

    def close(self) -> None:
        pass


class _RoomBackend(_RelayBackend):
    """People at `places`: every search finds one of them, in turns, and a crop finds who is in it and not painted over."""

    supports_bgr_crops = True

    def __init__(self, places) -> None:
        super().__init__(workers=2)
        self.places = places
        self.turn = 0

    def _one(self):
        self.turn += 1
        return [_dancer(self.places[self.turn % len(self.places)])]

    def crops_ready(self):
        return True

    def detect_video(self, image_rgb, timestamp_ms):
        return self._one()

    def submit_video_relay(self, image_rgb, timestamp_ms):
        fut: Future = Future()
        fut.set_result((self._one(), 10.0))
        return fut

    def detect_video_crops(self, image, timestamp_ms, crop_boxes, **_kw):
        h, w = image.shape[:2]
        out = []
        for box in crop_boxes:
            x0, y0, x1, y1 = box
            here = [p for p in self.places if x0 < p < x1 and int(image[int(0.45 * h), int(p * w)][0]) == 200]
            det = _dancer(here[0]) if here else None
            if det is not None:
                det.norm_landmarks = [
                    SimpleNamespace(x=(p.x - x0) / (x1 - x0), y=(p.y - y0) / (y1 - y0), z=0.0, visibility=.95, presence=.95)
                    for p in det.norm_landmarks
                ]
            out.append((det, box))
        return out


class _Camera:
    def __init__(self, frames: int) -> None:
        self._left = frames
        self.last_read_capture_ts = time.perf_counter()

    def read_synced(self, only_new: bool = True):
        if self._left <= 0:
            return False, None, None, 60.0
        self._left -= 1
        self.last_read_capture_ts = time.perf_counter()
        return True, np.full((240, 320, 3), 50 + self._left, np.uint8), None, 60.0

    def wait_for_new_frame(self, timeout: float = 0.01) -> bool:
        time.sleep(timeout)
        return False


class _Bridge:
    def __init__(self) -> None:
        self.writes = 0

    def write_pose_only(self, *args, **kwargs) -> None:
        self.writes += 1

    def write_image_and_mask(self, *args, **kwargs) -> None:
        pass

    def write(self, *args, **kwargs) -> None:
        self.writes += 1


class _Null:
    def __getattr__(self, name):
        return lambda *a, **k: None


class _Gpu:
    fallback_count = 0

    class caps:
        neural_backend = "mediapipe_cpu"

    def __getattr__(self, name):
        return lambda *a, **k: None


class TestRelayWorkers(unittest.TestCase):
    def test_two_workers_with_two_threads_each_on_8_plus_threads(self):
        from pose_backends.mediapipe.backend import default_pose_cpu_threads

        for cores in (0, 6, 8, 12):
            self.assertEqual(relay_worker_count(cores), 2)
        self.assertEqual(default_pose_cpu_threads(4), 1)
        self.assertEqual(default_pose_cpu_threads(6), 1)
        self.assertEqual(default_pose_cpu_threads(8), 2)
        self.assertEqual(default_pose_cpu_threads(12), 2)
        self.assertEqual(default_pose_cpu_threads(12, {"mediapipe_cpu_threads": 4}), 4)
        self.assertEqual(default_pose_cpu_threads(12, {"mediapipe_cpu_threads": 9}), 4)
        self.assertEqual(default_pose_cpu_threads(4, {"mediapipe_cpu_threads": 0}), 1)

    def test_factory_passes_the_threads_and_eco_mode_keeps_one(self):
        from unittest import mock

        import pose_backends
        from pose_backends.mediapipe import backend as be_mod

        seen = []
        with mock.patch.object(be_mod, "MediaPipePoseBackend", lambda **kw: seen.append(kw["cpu_threads"])):
            pose_backends.create_pose_backend({"mediapipe_cpu_threads": 3})
            pose_backends.create_pose_backend({"mediapipe_cpu_threads": 3, "low_end_mode": True})
        self.assertEqual(seen, [3, 1])

    def test_ring_buffers_match_the_worker_count(self):
        backend = _RelayBackend(workers=3)
        tracker = SkalitzTracker(max_players=1, backend=backend, cfg={"_target_fps": 60.0})
        try:
            jobs = [tracker.prepare_relay_job(np.full((240, 320, 3), v, np.uint8)) for v in (10, 90, 170, 250)]
            self.assertTrue(all(j is not None for j in jobs))
            ids = backend.relay_ids
            self.assertEqual(len(set(ids[:3])), 3, "3 jobs in flight need 3 distinct buffers")
            self.assertEqual(ids[3], ids[0], "the 4th frame reuses the 1st buffer")
            for j in jobs:
                tracker.finalize_relay_job(j)
        finally:
            tracker.close()

    def test_pose_worker_keeps_n_jobs_in_flight_and_publishes_all(self):
        backend = _RelayBackend(workers=3)
        tracker = SkalitzTracker(max_players=1, backend=backend, cfg={"_target_fps": 60.0})
        bridge = _Bridge()
        img = AsyncBridgeImageWorker(bridge)
        worker = AsyncPoseWorker(
            camera=_Camera(frames=7), tracker=tracker, bridge=bridge, image_worker=img,
            gesture_detector=_Null(), session_logger=_Null(), gpu_accel=_Gpu(),
            max_players=1, enable_1p_relay=True, relay_workers=3,
        )
        img.start()
        worker.start()
        try:
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and worker.total_frames < 7:
                time.sleep(0.01)
            self.assertIsNone(worker.last_error)
            self.assertEqual(worker.total_frames, 7, "every relay job is published, the last ones drained")
            self.assertEqual(tracker.frames_relay_1p, 7)
        finally:
            worker.stop(timeout=2.0)
            img.stop(timeout=1.5)
            tracker.close()


class TestSolo2PRelay(unittest.TestCase):
    def _tracker(self, probe_result=None):
        backend = _RelayBackend(workers=2, probe_result=probe_result)
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg={"_target_fps": 60.0})
        return tracker, backend

    @staticmethod
    def _follow(tracker, cx=0.30):
        tracker.slots[0].last_norm_landmarks = _dancer(cx).norm_landmarks
        tracker.slots[0]._dt_since_detection = 0.0

    def test_one_dancer_in_2p_uses_the_relay_and_probes(self):
        tracker, backend = self._tracker()
        try:
            self._follow(tracker)
            job = tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8))
            self.assertIsNotNone(job, "2P with nobody / one dancer tracked takes the fast relay path")
            self.assertEqual(backend.probe_calls, 1)
            tracker.finalize_relay_job(job)
            # the probe runs at most every SOLO_2P_PROBE_INTERVAL_S
            job2 = tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8))
            self.assertEqual(backend.probe_calls, 1)
            tracker.finalize_relay_job(job2)
        finally:
            tracker.close()

    def test_probe_seeing_a_second_dancer_switches_to_full_2p(self):
        tracker, backend = self._tracker(probe_result=[_dancer(0.70)])
        try:
            self._follow(tracker)
            job = tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8))
            self.assertIsNotNone(job)
            tracker.finalize_relay_job(job)
            # one probe seeing a second dancer is not enough: it must repeat in the next probe
            # (still-picture frames, but a pending hit is never skipped for lack of motion)
            self._follow(tracker)
            tracker._solo_probe_next_ts = 0.0
            job = tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8))
            self.assertIsNotNone(job, "a single probe hit keeps the fast path")
            tracker.finalize_relay_job(job)
            self.assertEqual(backend.probe_calls, 2)
            # the second hit in a row -> full 2P path for a while
            self._follow(tracker)
            self.assertIsNone(tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8)))
            self.assertGreater(tracker._duo_hold_until, time.perf_counter() + 1.0)
        finally:
            tracker.close()

    def test_probe_hits_need_not_be_in_a_row(self):
        tracker, _ = self._tracker()
        try:
            self._follow(tracker)
            now = time.perf_counter()

            def read(at, *dets):
                fut: Future = Future()
                fut.set_result(list(dets))
                tracker._solo_probe_future = fut
                tracker._collect_probe(now + at, 1)
                return tracker._squad_seed_frames

            self.assertEqual(read(0.0, _dancer(0.70)), 0)
            self.assertEqual(read(0.3), 0, "a miss in between")
            self.assertGreater(read(0.6, _dancer(0.70)), 0, "seen twice within a second")
            tracker._squad_seed_frames = 0
            self.assertEqual(read(5.0, _dancer(0.70)), 0)
            self.assertEqual(read(6.5, _dancer(0.70)), 0, "two hits too far apart are two first hits")
        finally:
            tracker.close()

    def _dance(self, backend, frames):
        """Runs the tracker as the pose thread does, with player 1 followed at 0.30; slot centres per frame (30 a second)."""
        clock = [time.perf_counter()]
        patch = mock.patch("time.perf_counter", lambda: clock[0])
        patch.start()
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg={"_target_fps": 30.0})
        img, seen = np.full((240, 320, 3), 200, np.uint8), []
        try:
            self._follow(tracker)
            for _ in range(frames):
                clock[0] += 1 / 30
                job = tracker.prepare_relay_job(img)
                if job is not None:
                    tracker.finalize_relay_job(job)
                else:
                    tracker.process_frame_multi(img)
                seen.append([
                    round(tracker._shoulder_centre(s.last_norm_landmarks)[0], 2) if s.is_currently_tracked else None
                    for s in tracker.slots[:2]
                ])
        finally:
            patch.stop()
            tracker.close()
        return seen

    def test_relay_lanes_on_two_people_do_not_take_turns_in_one_slot(self):
        """Two lanes that each hold on to another person gave player 1 their poses in turns."""
        seen = self._dance(_RoomBackend([0.30, 0.70]), 20)
        self.assertEqual({a for a, _ in seen}, {0.30}, "player 1 never leaves their place")
        self.assertEqual(seen[-1][1], 0.70, "and the other person is followed as the second dancer")

    def test_a_dancer_who_changed_place_is_followed_there(self):
        """Nobody at the old place once the one found is painted over: the same dancer, somewhere else."""
        seen = self._dance(_RoomBackend([0.70]), 20)
        self.assertEqual(seen[-1], [0.70, None])

    def test_two_freshly_detected_slots_keep_the_full_2p_path(self):
        tracker, _ = self._tracker()
        try:
            tracker.slots[0].last_norm_landmarks = _dancer(0.3).norm_landmarks
            tracker.slots[1].last_norm_landmarks = _dancer(0.7).norm_landmarks
            self.assertIsNone(tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8)))
            self.assertIn("two dancers detected", tracker.path_diagnostics())
        finally:
            tracker.close()

    def test_one_dancer_refound_in_slot_2_stays_on_the_fast_path(self):
        # The in-game bug: the dancer was re-found in slot 2 while slot 1 still held their old pose
        # (coasting / identity lock), so the tracker believed two dancers were in view forever.
        tracker, _ = self._tracker()
        try:
            tracker.slots[0].last_norm_landmarks = _dancer(0.3).norm_landmarks
            tracker.slots[0]._dt_since_detection = 0.8  # no real detection for 0.8 s
            tracker.slots[1].last_norm_landmarks = _dancer(0.35).norm_landmarks
            self.assertTrue(tracker.slots[0].is_currently_tracked and tracker.slots[1].is_currently_tracked)
            job = tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8))
            self.assertIsNotNone(job, "one fresh dancer -> fast relay path")
            diag = tracker.path_diagnostics()
            self.assertIn("relay=1", diag)
            self.assertIn("P1: stale 0.8s", diag)
            self.assertIn("P2: detected", diag)
            tracker.finalize_relay_job(job)
            self.assertRegex(tracker.path_diagnostics(), r"relay_wait=\d+\.\dms post=\d+\.\dms")
        finally:
            tracker.close()

    def test_probe_ignores_the_same_dancer_and_weak_poses(self):
        tracker, _ = self._tracker()
        try:
            self.assertFalse(tracker._probe_sees_second_dancer([]))
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.5)]))
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.50), _dancer(0.55)]))
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.2), _dancer(0.8, vis=0.2)]))
            self.assertTrue(tracker._probe_sees_second_dancer([_dancer(0.25), _dancer(0.75)]))
            # one pose, far from the dancer already followed
            tracker.slots[0].last_norm_landmarks = _dancer(0.30).norm_landmarks
            self.assertTrue(tracker._probe_sees_second_dancer([_dancer(0.75)]))
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.33)]))
            # a small partial body (the in-game ghost was 22% of the image tall) is not a dancer
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.25), _dancer(0.75, h=0.22)]))
            self.assertFalse(tracker._probe_sees_second_dancer([_dancer(0.75, h=0.22)]))
            self.assertTrue(tracker._probe_sees_second_dancer([_dancer(0.75, h=0.55)]))
        finally:
            tracker.close()

    def test_switch_can_be_turned_off(self):
        backend = _RelayBackend(workers=2)
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg={"_target_fps": 60.0, "solo_relay_2p_enabled": False})
        try:
            self.assertIsNone(tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8)))
        finally:
            tracker.close()

    def test_auto_quality_uses_a_fixed_480px_width(self):
        tracker, _ = self._tracker()
        try:
            tracker._apply_quality_settings({"infer_quality_mode": "auto"})
            self.assertEqual(tracker._fixed_infer_max_w, 480)
            self.assertFalse(hasattr(tracker, "_update_adaptive_infer_width"))
        finally:
            tracker.close()


class TestRealMediaPipeRelay(unittest.TestCase):
    """The real backend: 3 relay workers round-robin and the 2P probe (skipped without the model)."""

    def test_backend_round_robin_and_probe(self):
        model = REPO / "models" / "pose_landmarker_full.task"
        if not model.is_file():
            self.skipTest("MediaPipe model not available")
        from pose_backends.mediapipe.backend import MediaPipePoseBackend

        be = MediaPipePoseBackend(model_path=model, max_players=2, use_segmentation=False, cpu_threads=2)
        try:
            self.assertEqual(be.cpu_threads, 2)
            be.set_relay_worker_count(3)
            rgb = np.zeros((240, 320, 3), np.uint8)
            futs = [be.submit_video_relay(rgb, 10 + i) for i in range(4)]
            self.assertTrue(all(f is not None for f in futs))
            for f in futs:
                dets, ms = f.result(timeout=30)
                self.assertEqual(dets, [])
            self.assertEqual(len(be._relay_detectors), 3)
            self.assertEqual(be._relay_next_idx, 1, "4 jobs over 3 workers wrap to worker 1")
            probe = be.submit_second_player_probe(rgb.copy(), 100)
            self.assertIsNotNone(probe)
            self.assertEqual(probe.result(timeout=30), [])
            names = [t.name for t in threading.enumerate()]
            self.assertTrue(any(n.startswith("MP2PProbe") for n in names))
        finally:
            be.close()
        self.assertIsNone(be._probe_detector)


class TestSilhouetteAndStereoFixes(unittest.TestCase):
    """The silhouette writer keeps the camera image, and 2P stereo arm rescue no longer errors."""

    def test_mask_only_frame_keeps_the_pending_camera_image(self):
        worker = AsyncBridgeImageWorker(SimpleNamespace(write_image_only=lambda *a, **k: None), bgra_fps_cap=30.0)
        worker._running = True  # no thread: inspect the pending slot directly
        frame = np.full((8, 8, 3), 7, np.uint8)
        mask = np.ones((240, 320), np.uint8)
        worker.submit(frame, mask, tracked=True, tracked_mask=1)
        worker.submit(frame * 0, mask, tracked=True, tracked_mask=1)  # inside the 30 Hz window: mask only
        pending = worker._pending
        self.assertFalse(pending[5], "the replaced frame's camera image must still be written")
        self.assertEqual(int(pending[0][0, 0, 0]), 7)
        self.assertEqual(worker.dropped_stale, 1)
        worker._running = False

    def test_2p_arm_rescue_gets_only_the_arguments_it_accepts(self):
        from skalitz.engine.player_slot import PlayerSlotState
        from skalitz.vision.body_mask import build_body_mask, extract_joints_2d

        calls = []

        class _StrictStereo:
            _supports_slot_index = True
            _supports_skip_non_arm_lk = True
            calibrator = SimpleNamespace(rectify=lambda a, b: (a, b))

            def triangulate_sparse_joints(self, l, r, joints, primary_eye="right", slot_index=0, skip_non_arm_lk=False):
                calls.append(("tri", skip_non_arm_lk))
                return {j: (0.0, 0.0, 2.0, 0.9) for j in joints}

            def rescue_occluded_arm_depth(self, l, r, joints, existing, parent_z_m, primary_eye="right", slot_index=0):
                calls.append(("rescue", slot_index))
                return {}

            def __getattr__(self, name):
                raise AttributeError(name)

        slot = PlayerSlotState(0)
        lm = _dancer(0.5).norm_landmarks
        for i in (13, 14, 15, 16):  # elbows and wrists half visible -> arm rescue runs
            lm[i] = SimpleNamespace(x=lm[i].x, y=lm[i].y, z=0.0, visibility=0.4, presence=0.9)
        frame = np.zeros((240, 320, 3), np.uint8)
        left = np.zeros((240, 320), np.uint8)
        with mock.patch("builtins.print") as printed:
            slot.process_detection(
                lm, lm, None, frame, left, _StrictStereo(), "auto", extract_joints_2d, build_body_mask,
                1 / 60, 320, 240, multi_player_mode=True,
            )
        self.assertIn(("tri", True), calls)
        self.assertIn(("rescue", 0), calls)
        self.assertFalse(any("fallback to mono" in str(c) for c in printed.call_args_list))


class TestSilhouettePacing(unittest.TestCase):
    """The silhouette for the game is built on an even 30 Hz grid, not after every pose."""

    def _worker(self, hz=30.0):
        w = AsyncPoseWorker.__new__(AsyncPoseWorker)
        w._sil_period = (1.0 / hz) if hz > 0 else 0.0
        w._next_sil_due = 0.0
        return w

    def test_60_poses_per_second_give_30_silhouettes_per_second(self):
        w = self._worker()
        taken = [t for t in (i / 60.0 for i in range(1, 601)) if w._take_silhouette_slot(t)]
        self.assertIn(len(taken), (299, 300, 301))
        gaps = [b - a for a, b in zip(taken, taken[1:], strict=False)]
        self.assertLess(max(gaps), 0.034 + 1e-9)

    def test_31_poses_per_second_keep_every_pose_and_never_burst(self):
        w = self._worker()
        times = [i / 31.0 for i in range(1, 311)]
        taken = [t for t in times if w._take_silhouette_slot(t)]
        self.assertGreaterEqual(len(taken), 300)
        # after a 0.5 s stall the grid re-anchors instead of handing out several slots at once
        w._take_silhouette_slot(20.0)
        self.assertFalse(w._take_silhouette_slot(20.001))

    def test_session_turns_the_image_cap_off_when_paced(self):
        from sensor.config_manager import DEFAULT_CONFIG
        self.assertEqual(DEFAULT_CONFIG["ipc_silhouette_hz"], 30.0)
        src = (Path(__file__).resolve().parents[1] / "sensor" / "tracking_session.py").read_text(encoding="utf-8")
        self.assertIn("silhouette_hz=silhouette_hz", src)


class TestSchedulerAndGpuAssist(unittest.TestCase):
    def test_silhouette_writer_is_not_pinned_to_efficiency_cores(self):
        from sensor.cpu_scheduler import CpuScheduler
        self.assertNotIn("ipc_image", CpuScheduler.AUX_AFFINITY_ROLES)
        self.assertIn("preview", CpuScheduler.AUX_AFFINITY_ROLES)


class _ProbeBackend(_RelayBackend):
    """Keeps a copy of each probe image."""

    def __init__(self) -> None:
        super().__init__(workers=2)
        self.probe_images = []

    def submit_second_player_probe(self, image_rgb, timestamp_ms):
        self.probe_images.append(image_rgb.copy())
        return super().submit_second_player_probe(image_rgb, timestamp_ms)


class TestCheaperProbe(unittest.TestCase):
    def setUp(self):
        self.backend = _ProbeBackend()
        self.tracker = SkalitzTracker(max_players=2, backend=self.backend, cfg={"_target_fps": 60.0})

    def tearDown(self):
        self.tracker.close()

    def _probe(self, frame, now):
        self.tracker._solo_probe_future = None
        self.tracker._maybe_probe_second_player(frame, int(now * 1000), now)

    def test_no_probe_while_nobody_is_followed(self):
        self._probe(np.zeros((300, 480, 3), np.uint8), 10.0)
        self.assertEqual(self.backend.probe_calls, 0)

    def test_the_followed_dancer_is_hidden_from_the_probe(self):
        self.tracker.slots[0].last_norm_landmarks = _dancer(0.30).norm_landmarks
        frame = np.full((300, 480, 3), 200, np.uint8)
        self._probe(frame, 10.0)
        self.assertEqual(self.backend.probe_calls, 1)
        img = self.backend.probe_images[0]
        x = int(0.30 * 480)
        self.assertTrue((img[:, x] == 114).all(), "the dancer's column is grey")
        self.assertTrue((img[:, int(0.8 * 480)] == 200).all(), "the rest is untouched")
        self.assertTrue((frame == 200).all(), "the relay frame itself is not changed")

    def test_probe_runs_only_on_motion_or_every_2_s(self):
        self.tracker.slots[0].last_norm_landmarks = _dancer(0.30).norm_landmarks
        still = np.full((300, 480, 3), 90, np.uint8)
        self._probe(still, 10.0)
        self._probe(still, 10.4)
        self._probe(still, 10.8)
        self.assertEqual(self.backend.probe_calls, 1, "nothing moved: probes skipped")
        moved = still.copy()
        moved[60:260, 340:400] = 230  # someone walks in on the right
        self._probe(moved, 11.2)
        self.assertEqual(self.backend.probe_calls, 2)
        changed_only_inside = moved.copy()
        changed_only_inside[:, 120:170] = 10  # the followed dancer moving inside their own column
        self._probe(changed_only_inside, 11.6)
        self.assertEqual(self.backend.probe_calls, 2)
        self._probe(changed_only_inside, 13.7)
        self.assertEqual(self.backend.probe_calls, 3, "forced after SOLO_2P_PROBE_FORCE_S")
        diag = self.tracker.path_diagnostics()
        self.assertIn("probes=3/6", diag)


class _DuoBackend(_RelayBackend):
    """Adds the pipelined 2P crop lanes; `miss` makes the next jobs return no detection for P2."""

    supports_bgr_crops = True

    def __init__(self) -> None:
        super().__init__(workers=2)
        self.lanes_seen = []
        self.lanes_asked = []
        self.sync_crop_calls = 0
        self.miss = False

    def _ensure_crop_lanes(self, lanes):
        self.lanes_asked.append(lanes)
        return True

    def _crop_result(self, boxes):
        out = []
        for idx, box in enumerate(boxes):
            det = None if (self.miss and idx == 1) else _dancer(0.5)
            out.append((det, box))
        return out

    def submit_video_crops(self, image_bgr, timestamp_ms, crop_boxes, lane, *, max_crop_w=256):
        self.lanes_seen.append(lane)
        fut: Future = Future()
        fut.set_result((self._crop_result(crop_boxes), 12.0))
        return fut

    def detect_video_crops(self, image, timestamp_ms, crop_boxes, **_kw):
        self.sync_crop_calls += 1
        return self._crop_result(crop_boxes)


class TestPipelined2PCrops(unittest.TestCase):
    def _tracker(self, cfg=None):
        backend = _DuoBackend()
        tracker = SkalitzTracker(max_players=2, backend=backend, cfg=dict({"_target_fps": 60.0}, **(cfg or {})))
        tracker.slots[0].last_norm_landmarks = _dancer(0.25).norm_landmarks
        tracker.slots[1].last_norm_landmarks = _dancer(0.75).norm_landmarks
        return tracker, backend

    def test_two_dancers_apart_alternate_crop_lanes(self):
        tracker, backend = self._tracker()
        try:
            frame = np.zeros((240, 320, 3), np.uint8)
            jobs = [tracker.prepare_relay_job(frame) for _ in range(3)]
            self.assertTrue(all(j is not None and j.duo_crops for j in jobs))
            self.assertEqual(backend.lanes_seen, [0, 1, 0], "consecutive frames go to alternating lanes")
            self.assertEqual(backend.lanes_asked[-1], 2, "one lane per relay worker")
            self.assertEqual(backend.relay_ids, [], "the 1-dancer relay is not used")
            self.assertIn("duo=3", tracker.path_diagnostics())
            for j in jobs:
                tracker.finalize_relay_job(j)
            self.assertEqual(tracker.frames_parallel_2p, 3)
            self.assertEqual(tracker.frames_relay_1p, 0)
        finally:
            tracker.close()

    def test_a_missed_crop_sends_the_next_frames_down_the_sync_path(self):
        tracker, backend = self._tracker()
        try:
            frame = np.zeros((240, 320, 3), np.uint8)
            backend.miss = True
            job = tracker.prepare_relay_job(frame)
            self.assertIsNotNone(job)
            tracker.finalize_relay_job(job)
            self.assertEqual(tracker._parallel_2p_miss_cooldown, 4)
            self.assertIsNone(tracker.prepare_relay_job(frame))
            self.assertEqual(tracker._parallel_2p_miss_cooldown, 4, "only the sync path counts the cooldown down")
        finally:
            tracker.close()

    def test_two_crops_of_the_same_person_are_one_and_a_miss(self):
        """Dancers coming close: the crop of one shows the other, who was given to both."""
        tracker, _ = self._tracker()
        try:
            out = tracker._remap_duo_crops([(_dancer(0.75), (0.0, 0.0, 0.5, 1.0)), (_dancer(0.125), (0.3, 0.0, 0.9, 1.0))])
            self.assertEqual([round(tracker._shoulder_centre(d.norm_landmarks)[0], 3) for d in out], [0.375])
            self.assertEqual(tracker._parallel_2p_miss_cooldown, 4, "the other one is looked for in the full picture")
            tracker._parallel_2p_miss_cooldown = 0
            self.assertEqual(len(tracker._remap_duo_crops([(_dancer(0.5), (0.0, 0.0, 0.5, 1.0)), (_dancer(0.5), (0.5, 0.0, 1.0, 1.0))])), 2)
            self.assertEqual(tracker._parallel_2p_miss_cooldown, 0)
        finally:
            tracker.close()

    def test_crossover_and_switch_off_keep_the_sync_path(self):
        tracker, backend = self._tracker({"pipelined_2p_enabled": False})
        try:
            self.assertIsNone(tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8)))
        finally:
            tracker.close()
        tracker, backend = self._tracker()
        try:
            tracker.slots[1].last_norm_landmarks = _dancer(0.35).norm_landmarks  # too close: crossover
            self.assertIsNone(tracker.prepare_relay_job(np.zeros((240, 320, 3), np.uint8)))
            self.assertEqual(backend.lanes_seen, [])
        finally:
            tracker.close()


class TestRealMediaPipeCropLanes(unittest.TestCase):
    def test_lanes_infer_both_crops_and_close(self):
        model = REPO / "models" / "pose_landmarker_full.task"
        if not model.is_file():
            self.skipTest("MediaPipe model not available")
        from pose_backends.mediapipe.backend import MediaPipePoseBackend

        be = MediaPipePoseBackend(model_path=model, max_players=2, use_segmentation=False, cpu_threads=1)
        try:
            self.assertTrue(be._ensure_crop_lanes(2))
            self.assertEqual(len(be._extra_crop_lanes), 1)
            frame = np.zeros((400, 640, 3), np.uint8)
            boxes = [(0.0, 0.1, 0.45, 1.0), (0.55, 0.1, 1.0, 1.0)]
            futs = [be.submit_video_crops(frame, 10 + i, boxes, i % 2) for i in range(4)]
            for f in futs:
                out, ms = f.result(timeout=30)
                self.assertEqual([d for d, _ in out], [None, None])
                self.assertAlmostEqual(out[1][1][0], 0.55, places=2)
                self.assertGreaterEqual(ms, 0.0)
            self.assertIsNone(be.submit_video_crops(frame, 99, boxes, 5), "no such lane")
            self.assertTrue(any(t.name.startswith("MP2PLane1") for t in threading.enumerate()))
        finally:
            be.close()
        self.assertEqual(be._extra_crop_lanes, [])


if __name__ == "__main__":
    unittest.main()
