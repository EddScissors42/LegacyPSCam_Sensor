"""
Characterization tests for AsyncPoseWorker._loop / _publish_result.

The loop runs synchronously on the test thread (no start()), with recording fakes and a fake clock,
so every trace is deterministic. They pin the relay FIFO order, the stall report, the IPC call
arguments, the display/mask build matrix, telemetry, the RenderPacket and the buffer refcounts.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from skalitz.engine import async_pipeline as ap
from skalitz.engine.async_pipeline import AsyncPoseWorker, ManagedFrameBuffer


class FakeTime:
    """Monotonic fake clock: every perf_counter() call advances `step` seconds."""

    def __init__(self, start: float = 100.0, step: float = 0.001) -> None:
        self.t = start
        self.step = step
        self.perf_calls = 0

    def perf_counter(self) -> float:
        v = self.t
        self.t += self.step
        self.perf_calls += 1
        return v

    def time(self) -> float:
        return 1_700_000_000.0 + self.t

    def sleep(self, s: float) -> None:
        self.t += s

    def advance(self, s: float) -> None:
        self.t += s


class FakeFuture:
    def __init__(self, trace: list, tag: int) -> None:
        self.trace = trace
        self.tag = tag
        self._done = False
        self.callbacks = []

    def done(self) -> bool:
        return self._done

    def set_done(self) -> None:
        self._done = True
        for cb in self.callbacks:
            cb(self)

    def add_done_callback(self, cb) -> None:
        self.callbacks.append(cb)

    def result(self, timeout=None):
        self.trace.append(("future.result", self.tag, timeout))
        return None


def make_frame(tag: int, w: int = 640, h: int = 480, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed + tag)
    frame = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    frame[0, 0, 0] = tag
    return frame


def frame_tag(frame) -> int:
    return int(frame[0, 0, 0])


def make_player(tag: int, tracked: bool = True, head=(100.4, 50.6, 0.9), **extra):
    kj = [(float(tag), 0.01 * i, 2.0, 0.9) for i in range(25)]
    pj = [(10.0 + i, 20.0 + i, 0.9) for i in range(25)]
    pj[3] = head
    ns = SimpleNamespace(
        tracked=tracked, kinect_joints=kj, body25=("b25", tag), pixel_joints=pj, pixel_hand_details=None
    )
    for k, v in extra.items():
        setattr(ns, k, v)
    return ns


def make_result(players, tracked_mask: int, body_mask=None, pending=None, primary="auto"):
    if primary == "auto":
        primary = players[0] if players else None
    res = SimpleNamespace(
        any_tracked=tracked_mask > 0,
        primary_player=primary,
        player_index_mask=body_mask,
        players=players,
        tracked_mask=tracked_mask,
    )
    if pending is not None:
        res.pending_mask_jobs = pending
    return res


def default_result(frame):
    tag = frame_tag(frame)
    return make_result([make_player(tag)], 1)


class FakeJob:
    def __init__(self, tag: int, frame, future: FakeFuture) -> None:
        self.tag = tag
        self.frame = frame
        self.future = future


class FakeTracker:
    """Full process_frame_multi signature + optional relay API."""

    def __init__(self, trace, result_for=default_result, *, relay=False, call_cb=True, none_for=(), raise_exc=None):
        self.trace = trace
        self.result_for = result_for
        self.call_cb = call_cb
        self.none_for = set(none_for)
        self.raise_exc = raise_exc
        self.calibrator = SimpleNamespace(is_calibrated=True, calibration_tier="tier2")
        self.stereo_mode = "disabled"
        self.jobs = {}
        self.cpu_ms = []
        self.recalibrations = 0
        if relay:
            self.prepare_relay_job = self._prepare_relay_job
            self.finalize_relay_job = self._finalize_relay_job

    def _cb(self, on_pose_ready, res):
        if on_pose_ready is not None and self.call_cb:
            on_pose_ready(res.players, res.tracked_mask)

    def process_frame_multi(
        self, frame, frame_left=None, primary_eye="right", capture_ts=None, on_pose_ready=None, offload_mask=False
    ):
        self.trace.append(
            ("process_frame_multi", frame_tag(frame), frame_left, primary_eye, capture_ts,
             on_pose_ready is not None, offload_mask)
        )
        if self.raise_exc is not None:
            raise self.raise_exc
        res = self.result_for(frame)
        self._cb(on_pose_ready, res)
        return res

    def _prepare_relay_job(self, frame, frame_left=None, primary_eye="right", capture_ts=None):
        tag = frame_tag(frame)
        self.trace.append(("prepare_relay_job", tag, frame_left, primary_eye, capture_ts))
        if tag in self.none_for:
            return None
        job = FakeJob(tag, frame, FakeFuture(self.trace, tag))
        self.jobs[tag] = job
        return job

    def _finalize_relay_job(self, job, on_pose_ready=None, offload_mask=False):
        self.trace.append(("finalize_relay_job", job.tag, on_pose_ready is not None, offload_mask))
        res = self.result_for(job.frame)
        self._cb(on_pose_ready, res)
        return res

    def report_loop_cpu_ms(self, ms):
        self.cpu_ms.append(ms)
        self.trace.append(("report_loop_cpu_ms",))

    def recalibrate(self):
        self.recalibrations += 1
        self.trace.append(("recalibrate",))


class TrackerNoOffload:
    """Older tracker: no offload_mask keyword."""

    def __init__(self, trace):
        self.trace = trace
        self.calibrator = None
        self.stereo_mode = "disabled"

    def process_frame_multi(self, frame, frame_left=None, primary_eye="right", capture_ts=None, on_pose_ready=None):
        self.trace.append(("process_frame_multi", frame_tag(frame), on_pose_ready is not None))
        res = default_result(frame)
        if on_pose_ready is not None:
            on_pose_ready(res.players, res.tracked_mask)
        return res


class TrackerNoCallback:
    """Oldest tracker: neither on_pose_ready nor offload_mask."""

    def __init__(self, trace):
        self.trace = trace
        self.calibrator = None
        self.stereo_mode = "disabled"

    def process_frame_multi(self, frame, frame_left=None, primary_eye="right", capture_ts=None):
        self.trace.append(("process_frame_multi", frame_tag(frame)))
        return default_result(frame)


class SplitBridge:
    def __init__(self, trace):
        self.trace = trace
        self.calls = []

    def write_pose_only(self, players, tracked_mask=0, players_body25=None, head_uv=None):
        self.calls.append((players, tracked_mask, players_body25, head_uv))
        tags = [None if p is None else int(p[0][0]) for p in players]
        self.trace.append(("write_pose_only", tuple(tags), tracked_mask, head_uv))


class LegacyBridge:
    def __init__(self, trace):
        self.trace = trace
        self.calls = []
        self.snapshots = []

    def write_multi(self, players, frame, mask, **kw):
        self.calls.append((players, frame, mask, kw))
        self.snapshots.append(None if frame is None else frame.copy())
        self.trace.append(("write_multi", kw.get("tracked_mask")))


class FakeImageWorker:
    def __init__(self, trace, display_mask_buf=None, diagnostics=None):
        self.trace = trace
        self.calls = []
        self.snapshots = []  # copies taken at submit time: pool slots are reused by later frames
        self.display_mask_buf = display_mask_buf
        if diagnostics is not None:
            self.diagnostics = lambda: diagnostics

    def submit(self, frame, mask, **kw):
        mf = kw.get("managed_frame")
        self.calls.append((frame, mask, kw, None if mf is None else mf.refcount))
        self.snapshots.append(None if frame is None else frame.copy())
        self.trace.append(("image.submit", kw.get("tracked"), kw.get("skip_bgra")))

    def retain_latest_display_mask(self):
        self.trace.append(("retain_latest_display_mask",))
        if self.display_mask_buf is None:
            return None
        return self.display_mask_buf.retain()


class FakeGesture:
    def __init__(self, trace):
        self.trace = trace
        self.calls = []

    def update_multi(self, players_px, is_tracked=False):
        self.calls.append((players_px, is_tracked))
        self.trace.append(("gesture.update_multi", is_tracked))
        return {"gesture": len(self.calls)}


class FakeLogger:
    def __init__(self, trace):
        self.trace = trace
        self.samples = []
        self.throttled = []
        self.events = []

    def record_telemetry_sample(self, **kw):
        self.samples.append(kw)
        self.trace.append(("record_telemetry_sample",))

    def log_throttled(self, key, level, cat, msg, interval_s=None):
        self.throttled.append((key, level, cat, msg, interval_s))
        self.trace.append(("log_throttled", key))

    def log_event(self, level, cat, msg):
        self.events.append((level, cat, msg))
        self.trace.append(("log_event", cat))


def make_gpu_accel():
    return SimpleNamespace(
        active_backend="cpu",
        last_preproc_ms=0.5,
        last_infer_ms=7.0,
        caps=SimpleNamespace(neural_backend="xnnpack"),
        preproc_ms_ema=0.5,
        infer_ms_ema=7.0,
        frames_gpu=0,
        frames_cpu=3,
        fallback_count=0,
    )


class ScriptCamera:
    """Plays a script: frame tuples, None (empty read) or zero-arg callables (run, no read consumed)."""

    def __init__(self, trace, script, *, synced=False, wait=True, wake=False, tail_reads=1, capture_ts=None):
        self.trace = trace
        self.script = list(script)
        self.tail_reads = tail_reads
        self.tail = 0
        self.worker = None
        self.clock = None
        self.wakes = 0
        self.last_read_capture_ts = capture_ts
        if synced:
            self.read_synced = self._read_synced
        if wait:
            self.wait_for_new_frame = self._wait
        if wake:
            self.wake_waiters = self._wake

    def _next(self):
        while self.script and callable(self.script[0]):
            self.script.pop(0)()
        if self.script:
            return self.script.pop(0)
        self.tail += 1
        if self.tail >= self.tail_reads:
            self.worker._stop_local.set()
        return None

    def read(self, only_new=True):
        item = self._next()
        if item is None:
            return False, None, 0.0
        if isinstance(item, dict):
            self.last_read_capture_ts = item.get("ts", self.last_read_capture_ts)
            return True, item["frame"], item.get("fps", 30.0)
        return True, item[0], item[1]

    def _read_synced(self, only_new=True):
        item = self._next()
        if item is None:
            return False, None, None, 0.0
        return True, item[0], (item[2] if len(item) > 2 else None), item[1]

    def _wait(self, timeout=None):
        self.trace.append(("wait_for_new_frame", timeout))
        self.clock.advance(timeout)

    def _wake(self):
        self.wakes += 1


class PoseWorkerHarness(unittest.TestCase):
    def setUp(self):
        self.clock = FakeTime()
        patcher = mock.patch.object(ap, "time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.trace = []

    def build(
        self,
        script,
        *,
        tracker=None,
        bridge="split",
        image_worker="default",
        relay=False,
        relay_workers=2,
        max_players=1,
        silhouette_hz=0.0,
        fps_cap=0.0,
        camera_kw=None,
        gpu_aux=None,
        preview=(True, False),
        stall_s=None,
        ps4_eye="right",
    ):
        self.camera = ScriptCamera(self.trace, script, **(camera_kw or {}))
        self.camera.clock = self.clock
        self.tracker = tracker if tracker is not None else FakeTracker(self.trace, relay=relay)
        self.bridge = SplitBridge(self.trace) if bridge == "split" else LegacyBridge(self.trace)
        self.image_worker = FakeImageWorker(self.trace) if image_worker == "default" else image_worker
        self.gesture = FakeGesture(self.trace)
        self.logger = FakeLogger(self.trace)
        worker = AsyncPoseWorker(
            camera=self.camera,
            tracker=self.tracker,
            bridge=self.bridge,
            image_worker=self.image_worker,
            gesture_detector=self.gesture,
            session_logger=self.logger,
            gpu_accel=make_gpu_accel(),
            ps4_eye=ps4_eye,
            max_players=max_players,
            gpu_aux_worker=gpu_aux,
            enable_1p_relay=relay,
            relay_workers=relay_workers,
            silhouette_hz=silhouette_hz,
            fps_cap=fps_cap,
        )
        if stall_s is not None:
            worker.CAMERA_STALL_S = stall_s
        worker.set_preview_visibility(*preview)
        self.camera.worker = worker
        self.worker = worker
        return worker

    def run_loop(self):
        self.worker._loop()
        return self.worker

    def names(self, *keep):
        return [e for e in self.trace if e[0] in keep]


class TestSyncPathAndHeadAnchor(PoseWorkerHarness):
    def test_early_publish_uses_the_raw_head_uv_and_skips_the_late_write(self):
        self.build([(make_frame(1), 30.0)])
        self.run_loop()
        self.assertIsNone(self.worker.last_error)
        pose = self.names("write_pose_only")
        self.assertEqual(len(pose), 1)
        _, tags, mask, h_uv = pose[0]
        self.assertEqual((tags, mask), ((1,), 1))
        self.assertAlmostEqual(h_uv[0], (639 - 100.4) / 640.0, places=12)
        self.assertAlmostEqual(h_uv[1], 50.6 / 480.0, places=12)
        self.assertEqual(self.names("process_frame_multi"), [("process_frame_multi", 1, None, "right", None, True, True)])
        self.assertEqual(self.bridge.calls[0][2], [("b25", 1)])

    def test_late_write_uses_the_display_head_uv(self):
        tracker = FakeTracker(self.trace, call_cb=False)
        self.build([(make_frame(1), 30.0)], tracker=tracker)
        self.run_loop()
        pose = self.names("write_pose_only")
        self.assertEqual(len(pose), 1)
        self.assertEqual(pose[0][3], (539 / 640.0, 51 / 480.0))

    def test_head_anchor_is_the_first_slot_in_the_tracked_mask(self):
        def result_for(frame):
            return make_result(
                [make_player(1, head=(100.4, 50.6, 0.9)), make_player(2, head=(300.0, 200.0, 0.8))], 0b10
            )

        tracker = FakeTracker(self.trace, result_for)
        self.build([(make_frame(1), 30.0)], tracker=tracker, max_players=2)
        self.run_loop()
        _, tags, mask, h_uv = self.names("write_pose_only")[0]
        self.assertEqual((tags, mask), ((1, 2), 2))
        self.assertEqual(h_uv, ((639 - 300.0) / 640.0, 200.0 / 480.0))

        self.trace.clear()
        tracker2 = FakeTracker(self.trace, result_for, call_cb=False)
        self.build([(make_frame(1), 30.0)], tracker=tracker2, max_players=2)
        self.run_loop()
        self.assertEqual(self.names("write_pose_only")[0][3], (339 / 640.0, 200 / 480.0))

    def test_low_confidence_head_gives_no_head_uv(self):
        def result_for(frame):
            return make_result([make_player(1, head=(100.0, 50.0, 0.05))], 1)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for))
        self.run_loop()
        self.assertIsNone(self.names("write_pose_only")[0][3])
        self.trace.clear()
        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for, call_cb=False))
        self.run_loop()
        self.assertIsNone(self.names("write_pose_only")[0][3])

    def test_untracked_frame_writes_empty_slots(self):
        def result_for(frame):
            return make_result([make_player(1, tracked=False)], 0, primary=None)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), max_players=3)
        self.run_loop()
        self.assertEqual(self.bridge.calls, [([None] * 3, 0, [None] * 3, None)])
        frame, mask, kw, _ref = self.image_worker.calls[0]
        self.assertIsNone(mask)
        self.assertEqual(
            set(kw), {"tracked", "tracked_mask", "skip_bgra", "managed_frame", "precomp_bgra"}
        )
        self.assertEqual((kw["tracked"], kw["tracked_mask"], kw["skip_bgra"]), (False, 0, False))
        self.assertIs(frame, kw["managed_frame"].array)

    def test_untracked_frame_without_early_publish_writes_late(self):
        def result_for(frame):
            return make_result([make_player(1, tracked=False)], 0, primary=None)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for, call_cb=False))
        self.run_loop()
        self.assertEqual(self.bridge.calls, [([None], 0, [None], None)])

    def test_side_effect_order_within_one_frame(self):
        gpu_aux = SimpleNamespace(
            submit=lambda seq, frame: self.trace.append(("gpu_aux.submit", seq, frame_tag(frame))),
            consume_ready_bgra=lambda: self.trace.append(("gpu_aux.consume",)) or None,
        )
        tracker = FakeTracker(self.trace, call_cb=False)
        self.build([(make_frame(1), 30.0), (make_frame(2), 30.0)], tracker=tracker, gpu_aux=gpu_aux)
        self.run_loop()
        names = [e[0] for e in self.trace]
        one = [
            "gpu_aux.submit", "process_frame_multi", "gesture.update_multi", "write_pose_only",
            "image.submit", "record_telemetry_sample", "log_throttled", "report_loop_cpu_ms",
        ]
        self.assertEqual(names, one + one + ["wait_for_new_frame"])
        self.assertEqual(self.trace[0], ("gpu_aux.submit", 1, 1))
        self.assertEqual(self.names("gpu_aux.submit")[1], ("gpu_aux.submit", 2, 2))
        self.assertEqual(self.worker.total_frames, 2)

    def test_tracked_submit_kwargs(self):
        body_mask = np.zeros((240, 320), np.uint8)
        body_mask[10:20, 5:9] = 255

        def result_for(frame):
            return make_result([make_player(1)], 1, body_mask=body_mask)

        frame = make_frame(1, 1280, 800)
        self.build([(frame, 60.0)], tracker=FakeTracker(self.trace, result_for))
        self.run_loop()
        disp, mask, kw, ref = self.image_worker.calls[0]
        self.assertEqual(
            set(kw),
            {"tracked", "tracked_mask", "skip_bgra", "mask_jobs", "managed_frame", "src_aspect", "precomp_bgra"},
        )
        self.assertEqual((kw["tracked"], kw["tracked_mask"], kw["skip_bgra"]), (True, 1, False))
        self.assertIsNone(kw["mask_jobs"])
        self.assertIsNone(kw["precomp_bgra"])
        self.assertEqual(kw["src_aspect"], 1280.0 / 800.0)
        self.assertEqual(ref, 1)
        self.assertTrue(np.array_equal(mask, cv2.flip(body_mask, 1)))
        expected = cv2.flip(cv2.resize(frame, (800, 500), interpolation=cv2.INTER_LINEAR), 1)
        self.assertTrue(np.array_equal(disp, expected))


class TestTypeErrorCascade(PoseWorkerHarness):
    def test_tracker_without_offload_mask_gets_the_second_signature(self):
        self.build([(make_frame(1), 30.0)], tracker=TrackerNoOffload(self.trace))
        self.run_loop()
        self.assertIsNone(self.worker.last_error)
        self.assertEqual(self.names("process_frame_multi"), [("process_frame_multi", 1, True)])
        self.assertEqual(len(self.names("write_pose_only")), 1)  # early only

    def test_tracker_without_callback_gets_the_third_signature_and_a_late_write(self):
        self.build([(make_frame(1), 30.0)], tracker=TrackerNoCallback(self.trace))
        self.run_loop()
        self.assertIsNone(self.worker.last_error)
        self.assertEqual(self.names("process_frame_multi"), [("process_frame_multi", 1)])
        pose = self.names("write_pose_only")
        self.assertEqual(len(pose), 1)
        self.assertEqual(pose[0][3], (539 / 640.0, 51 / 480.0))

    def test_genuine_type_error_is_not_retried_with_older_signatures(self):
        err = TypeError("boom inside the tracker")
        tracker = FakeTracker(self.trace, raise_exc=err)
        self.build([(make_frame(1), 30.0), (make_frame(2), 30.0)], tracker=tracker)
        self.run_loop()
        self.assertIs(self.worker.last_error, err)
        # Processed once, like any other tracker error: no second or third pass over the same frame
        calls = self.names("process_frame_multi")
        self.assertEqual([c[1] for c in calls], [1])
        self.assertEqual([c[5:] for c in calls], [(True, True)])
        self.assertEqual(self.names("write_pose_only"), [])

    def test_transient_type_error_does_not_process_the_frame_twice(self):
        tracker = FakeTracker(self.trace)
        real = tracker.process_frame_multi
        runs = []

        def flaky(frame, **kw):
            runs.append(frame_tag(frame))
            if len(runs) == 1:
                raise TypeError("unsupported operand type(s) for +: 'NoneType' and 'float'")
            return real(frame, **kw)

        tracker.process_frame_multi = flaky
        self.build([(make_frame(1), 30.0), (make_frame(2), 30.0)], tracker=tracker)
        self.run_loop()
        self.assertIsInstance(self.worker.last_error, TypeError)
        self.assertEqual(runs, [1])

    def test_type_error_inside_an_older_tracker_is_not_retried(self):
        tracker = TrackerNoOffload(self.trace)
        runs = []

        def pfm(frame, frame_left=None, primary_eye="right", capture_ts=None, on_pose_ready=None):
            runs.append(frame_tag(frame))
            raise TypeError("boom inside the older tracker")

        tracker.process_frame_multi = pfm
        self.build([(make_frame(1), 30.0)], tracker=tracker)
        self.run_loop()
        self.assertIsInstance(self.worker.last_error, TypeError)
        self.assertEqual(runs, [1])

    def test_rejected_keyword_detection(self):
        def oldest(frame, frame_left=None, primary_eye="right", capture_ts=None):
            return None

        for kw, names, expected in (
            ({"on_pose_ready": None, "offload_mask": False}, ("offload_mask", "on_pose_ready"), True),
            ({"offload_mask": False}, ("offload_mask", "on_pose_ready"), True),
            ({"on_pose_ready": None}, ("on_pose_ready",), True),
            ({"on_pose_ready": None}, ("offload_mask",), False),
        ):
            with self.assertRaises(TypeError) as ctx:
                oldest(None, **kw)
            self.assertIs(ap._rejects_keyword(ctx.exception, names), expected)
        self.assertFalse(ap._rejects_keyword(TypeError("'offload_mask' is not callable"), ("offload_mask",)))
        self.assertFalse(ap._rejects_keyword(TypeError("boom"), ("offload_mask", "on_pose_ready")))


class TestRelayFifo(PoseWorkerHarness):
    def _tags(self, name):
        return [e[1] for e in self.trace if e[0] == name]

    def test_fifo_with_two_workers_and_out_of_order_completion(self):
        script = [(make_frame(t), 30.0) for t in (1, 2, 3)]
        tracker = FakeTracker(self.trace, relay=True)
        script.insert(2, lambda: tracker.jobs[2].future.set_done())
        script.append(None)  # job 3 not done: nothing published
        script.append(lambda: tracker.jobs[3].future.set_done())
        script.append(None)
        self.build(script, tracker=tracker, relay=True, relay_workers=2, camera_kw={"wake": True})
        self.run_loop()
        self.assertIsNone(self.worker.last_error)
        self.assertEqual(self._tags("finalize_relay_job"), [1, 2, 3])
        self.assertEqual([e[1] for e in self.names("write_pose_only")], [(1,), (2,), (3,)])
        self.assertEqual(self.camera.wakes, 2)
        self.assertEqual(self.worker.total_frames, 3)
        # Publish exactly when the FIFO reaches relay_workers, never on the 1st submit
        names = [e[0] for e in self.trace if e[0] in ("prepare_relay_job", "finalize_relay_job")]
        self.assertEqual(
            names,
            ["prepare_relay_job", "prepare_relay_job", "finalize_relay_job", "prepare_relay_job",
             "finalize_relay_job", "finalize_relay_job"],
        )
        self.assertEqual(
            self.names("finalize_relay_job")[0], ("finalize_relay_job", 1, True, True)
        )
        # 3 fake-clock steps per publish (telemetry, path diagnostics, CPU report)
        self.assertEqual([round(v, 9) for v in self.tracker.cpu_ms], [3.0, 3.0, 3.0])

    def test_fifo_with_three_workers(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [(make_frame(t), 30.0) for t in (1, 2, 3, 4, 5)]
        script.insert(1, lambda: tracker.jobs[1].future.set_done())
        script += [
            lambda: tracker.jobs[5].future.set_done(),
            None,  # head 4 not done, 5 done: nothing
            lambda: tracker.jobs[4].future.set_done(),
            None,
            None,
        ]
        self.build(script, tracker=tracker, relay=True, relay_workers=3, camera_kw={"tail_reads": 2})
        self.run_loop()
        self.assertEqual(self._tags("finalize_relay_job"), [1, 2, 3, 4, 5])
        self.assertEqual([e[1] for e in self.names("write_pose_only")], [(1,), (2,), (3,), (4,), (5,)])
        order = [(e[0], e[1]) for e in self.trace if e[0] in ("prepare_relay_job", "finalize_relay_job")]
        self.assertEqual(
            order,
            [("prepare_relay_job", 1), ("prepare_relay_job", 2), ("prepare_relay_job", 3),
             ("finalize_relay_job", 1), ("prepare_relay_job", 4), ("finalize_relay_job", 2),
             ("prepare_relay_job", 5), ("finalize_relay_job", 3), ("finalize_relay_job", 4),
             ("finalize_relay_job", 5)],
        )
        self.assertEqual([round(v, 9) for v in tracker.cpu_ms], [3.0, 3.0, 3.0, 3.0, 3.0])

    def test_idle_path_publishes_only_a_done_head_and_never_reports_a_stall_with_jobs_in_flight(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [
            (make_frame(1), 30.0),
            (make_frame(2), 30.0),
            lambda: tracker.jobs[1].future.set_done(),
            None,  # head 1 done -> published
            None,  # head 2 not done
            lambda: self.clock.advance(2.0),
            None,  # still no stall: a job is in flight
            (make_frame(3), 30.0),
            lambda: tracker.jobs[3].future.set_done(),
            None,  # head 2 not done, 3 done: nothing
            lambda: self.clock.advance(2.0),
        ]
        self.build(script, tracker=tracker, relay=True, relay_workers=3, stall_s=0.75)
        self.run_loop()
        self.assertEqual(self._tags("finalize_relay_job"), [1])
        self.assertEqual(self.names("write_pose_only"), [("write_pose_only", (1,), 1, self.names("write_pose_only")[0][3])])
        self.assertEqual([k for k, *_ in self.logger.throttled if k == "camera_stall"], [])
        # Stop with 2 and 3 in flight: both awaited, never published
        self.assertEqual(self.names("future.result"), [("future.result", 2, 0.5), ("future.result", 3, 0.5)])
        self.assertEqual(self.worker.total_frames, 1)
        self.assertEqual(len(self.names("wait_for_new_frame")), 4)

    def test_idle_publish_uses_the_time_after_popleft(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [(make_frame(1), 30.0), lambda: tracker.jobs[1].future.set_done(), None]
        self.build(script, tracker=tracker, relay=True, relay_workers=2)
        self.run_loop()
        self.assertEqual(self._tags("finalize_relay_job"), [1])
        self.assertEqual([round(v, 9) for v in tracker.cpu_ms], [3.0])
        # The publishing idle read skips the wait; only the final (stopping) empty read waits
        self.assertEqual(self.names("wait_for_new_frame"), [("wait_for_new_frame", 0.01)])
        self.assertEqual(self.trace[-1], ("wait_for_new_frame", 0.01))

    def test_job_none_drains_in_order_then_runs_the_sync_path(self):
        tracker = FakeTracker(self.trace, relay=True, none_for={3})
        script = [(make_frame(t), 30.0) for t in (1, 2, 3)]
        self.build(script, tracker=tracker, relay=True, relay_workers=3)
        self.run_loop()
        order = [(e[0], e[1]) for e in self.trace
                 if e[0] in ("prepare_relay_job", "finalize_relay_job", "process_frame_multi")]
        self.assertEqual(
            order,
            [("prepare_relay_job", 1), ("prepare_relay_job", 2), ("prepare_relay_job", 3),
             ("finalize_relay_job", 1), ("finalize_relay_job", 2), ("process_frame_multi", 3)],
        )
        self.assertEqual([e[1] for e in self.names("write_pose_only")], [(1,), (2,), (3,)])
        # All three publishes share frame 3's loop start: the CPU time grows with each drained frame
        self.assertEqual([round(v, 9) for v in tracker.cpu_ms], [3.0, 6.0, 9.0])

    def test_recalibrate_drops_in_flight_jobs_without_publishing(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [
            (make_frame(1), 30.0),
            (make_frame(2), 30.0),
            lambda: self.worker.request_recalibrate(),
            None,
        ]
        self.build(script, tracker=tracker, relay=True, relay_workers=3, camera_kw={"tail_reads": 2})
        self.run_loop()
        self.assertEqual(self.names("finalize_relay_job"), [])
        self.assertEqual(self.worker.total_frames, 0)
        self.assertEqual(tracker.recalibrations, 1)
        self.assertFalse(self.worker._recalibrate_event.is_set())
        seq = [e for e in self.trace if e[0] in ("future.result", "recalibrate")]
        self.assertEqual(seq, [("future.result", 1, 0.5), ("future.result", 2, 0.5), ("recalibrate",)])

    def test_tracker_error_is_stored_and_the_loop_exits(self):
        err = RuntimeError("tracker died")
        tracker = FakeTracker(self.trace, raise_exc=err)
        self.build([(make_frame(1), 30.0), (make_frame(2), 30.0)], tracker=tracker)
        self.run_loop()
        self.assertIs(self.worker.last_error, err)
        self.assertEqual(len(self.names("process_frame_multi")), 1)

    def test_relay_with_legacy_bridge_passes_no_callback(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [(make_frame(1), 30.0), (make_frame(2), 30.0)]
        self.build(script, tracker=tracker, relay=True, bridge="legacy")
        self.run_loop()
        self.assertEqual(self.names("finalize_relay_job"), [("finalize_relay_job", 1, False, False)])
        self.assertEqual(self.names("write_multi"), [("write_multi", 1)])


class TestCameraStall(PoseWorkerHarness):
    def test_stall_reported_once_on_the_split_bridge(self):
        script = [(make_frame(1), 30.0)] + [None] * 12
        self.build(script, stall_s=0.05)
        self.run_loop()
        self.assertEqual([e[2] for e in self.names("write_pose_only")], [1, 0])
        self.assertEqual(self.bridge.calls[-1], ([None], 0, [None], None))
        frame, mask, kw, _ = self.image_worker.calls[-1]
        self.assertEqual((frame, mask, kw), (None, None, {"tracked": False, "tracked_mask": 0, "skip_bgra": True}))
        stall = [t for t in self.logger.throttled if t[0] == "camera_stall"]
        self.assertEqual(
            stall,
            [("camera_stall", "WARN", "PIPELINE",
              "No camera frame for 0.05s; player reported as not tracked.", 5.0)],
        )
        # Stall goes out on the 6th empty read (5 waits of 10 ms + clock steps)
        idx_stall = next(i for i, e in enumerate(self.trace) if e == ("write_pose_only", (None,), 0, None))
        waits_before = sum(1 for e in self.trace[:idx_stall] if e[0] == "wait_for_new_frame")
        self.assertEqual(waits_before, 5)

    def test_stall_on_the_legacy_bridge_and_sleep_without_wait(self):
        script = [(make_frame(1), 30.0)] + [None] * 40
        self.build(script, bridge="legacy", stall_s=0.05, max_players=2, camera_kw={"wait": False})
        self.run_loop()
        players, frame, mask, kw = self.bridge.calls[-1]
        self.assertEqual((players, frame, mask), ([None, None], None, None))
        self.assertEqual(kw, {"tracked_mask": 0, "skip_bgra": True, "players_body25": [None, None]})
        self.assertEqual(len(self.bridge.calls), 2)

    def test_no_stall_before_the_first_frame(self):
        self.build([None] * 20, stall_s=0.0)
        self.run_loop()
        self.assertEqual(self.bridge.calls, [])
        self.assertEqual(self.image_worker.calls, [])


class TestLegacyBridge(PoseWorkerHarness):
    def test_tracked_and_untracked_write_multi(self):
        body_mask = np.zeros((240, 320), np.uint8)
        body_mask[100:140, 10:30] = 255

        def result_for(frame):
            if frame_tag(frame) == 1:
                return make_result([make_player(1)], 1, body_mask=body_mask)
            return make_result([make_player(2, tracked=False)], 0, primary=None)

        f1, f2 = make_frame(1), make_frame(2)
        self.build([(f1, 30.0), (f2, 30.0)], tracker=FakeTracker(self.trace, result_for), bridge="legacy",
                   max_players=2)
        self.run_loop()
        self.assertEqual(self.names("process_frame_multi")[0][5:], (False, False))
        (p1, d1, m1, kw1), (p2, d2, m2, kw2) = self.bridge.calls
        self.assertEqual(p1, [make_player(1).kinect_joints])
        self.assertTrue(np.array_equal(self.bridge.snapshots[0], cv2.flip(f1, 1)))
        self.assertTrue(np.array_equal(m1, cv2.flip(body_mask, 1)))
        self.assertEqual(
            kw1, {"tracked_mask": 1, "skip_bgra": False, "players_body25": [("b25", 1)], "head_uv": (539 / 640.0, 51 / 480.0)}
        )
        self.assertEqual(p2, [None, None])
        self.assertTrue(np.array_equal(self.bridge.snapshots[1], cv2.flip(f2, 1)))
        self.assertIsNot(d1, d2)
        self.assertIsNone(m2)
        self.assertEqual(kw2, {"tracked_mask": 0, "skip_bgra": False, "players_body25": [None, None]})


class TestDisplayMatrix(PoseWorkerHarness):
    def latest(self):
        return self.worker._latest_packet

    def test_foreground_large_frame_is_resized_to_800(self):
        frame = make_frame(1, 1280, 800)
        self.build([(frame, 60.0)])
        self.run_loop()
        pkt = self.latest()
        self.assertEqual((pkt.fw, pkt.fh, pkt.prev_w, pkt.prev_h), (1280, 800, 800, 500))
        self.assertEqual(pkt.display_frame.shape, (500, 800, 3))
        self.assertIs(pkt.raw_frame, frame)
        sx, sy = 800 / 1280.0, 500 / 800.0
        expected_px = [(int(round((1279 - p[0]) * sx)), int(round(p[1] * sy)), p[2]) for p in make_player(1).pixel_joints]
        self.assertEqual(pkt.players_px, [expected_px])
        self.assertEqual(pkt.players_px[0][3], (737, 32, 0.9))
        self.assertEqual(pkt.cam_fps, 60.0)
        self.assertEqual(pkt.gesture_info, {"gesture": 1})
        self.assertEqual(self.gesture.calls[0], (pkt.players_px, True))

    def test_foreground_small_frame_is_identity(self):
        frame = make_frame(1, 320, 240)
        self.build([(frame, 30.0)])
        self.run_loop()
        pkt = self.latest()
        self.assertEqual((pkt.prev_w, pkt.prev_h), (320, 240))
        self.assertTrue(np.array_equal(pkt.display_frame, cv2.flip(frame, 1)))

    def test_foreground_height_floor_is_200(self):
        frame = make_frame(1, 1600, 160)
        self.build([(frame, 30.0)])
        self.run_loop()
        self.assertEqual((self.latest().prev_w, self.latest().prev_h), (800, 200))

    def test_background_is_640x480_and_skips_every_odd_frame_once_the_buffer_exists(self):
        frames = [(make_frame(t, 1280, 800), 30.0) for t in (1, 2, 3, 4, 5)]
        self.build(frames, preview=(False, False))
        self.run_loop()
        skips = [kw["skip_bgra"] for _f, _m, kw, _r in self.image_worker.calls]
        self.assertEqual(skips, [False, False, True, False, True])
        disp0 = self.image_worker.snapshots[0]
        expected = cv2.flip(cv2.resize(frames[0][0], (640, 480), interpolation=cv2.INTER_LINEAR), 1)
        self.assertTrue(np.array_equal(disp0, expected))
        self.assertIsNone(self.image_worker.calls[2][0])
        self.assertIsNone(self.image_worker.calls[2][2]["managed_frame"])
        pkt = self.latest()
        self.assertEqual((pkt.prev_w, pkt.prev_h), (640, 480))
        self.assertIsNone(pkt.display_frame)

    def test_background_640_frame_never_skips(self):
        frames = [(make_frame(t), 30.0) for t in (1, 2, 3)]
        self.build(frames, preview=(False, False))
        self.run_loop()
        self.assertEqual([kw["skip_bgra"] for _f, _m, kw, _r in self.image_worker.calls], [False, False, False])
        self.assertTrue(np.array_equal(self.image_worker.snapshots[0], cv2.flip(frames[0][0], 1)))

    def test_background_with_thumb_need_never_skips(self):
        frames = [(make_frame(t, 1280, 800), 30.0) for t in (1, 2, 3)]
        self.build(frames, preview=(False, True))
        self.run_loop()
        self.assertEqual([kw["skip_bgra"] for _f, _m, kw, _r in self.image_worker.calls], [False, False, False])

    def test_background_with_claimed_gpu_bgra_builds_no_display_frame(self):
        bgra = np.zeros((480, 640, 4), np.uint8)
        consumed = []
        gpu_aux = SimpleNamespace(
            submit=lambda seq, frame: None,
            consume_ready_bgra=lambda: consumed.append(1) or bgra,
        )
        self.build([(make_frame(1, 1280, 800), 30.0)], preview=(False, False), gpu_aux=gpu_aux)
        self.run_loop()
        disp, _m, kw, _r = self.image_worker.calls[0]
        self.assertIsNone(disp)
        self.assertIsNone(kw["managed_frame"])
        self.assertIs(kw["precomp_bgra"], bgra)
        self.assertEqual(consumed, [1])
        pkt = self.latest()
        self.assertEqual((pkt.prev_w, pkt.prev_h), (640, 480))
        self.assertIsNone(pkt.display_frame)

    def test_background_with_claimed_gpu_bgra_and_thumb_need_still_builds(self):
        bgra = np.zeros((480, 640, 4), np.uint8)
        gpu_aux = SimpleNamespace(submit=lambda seq, frame: None, consume_ready_bgra=lambda: bgra)
        self.build([(make_frame(1, 1280, 800), 30.0)], preview=(False, True), gpu_aux=gpu_aux)
        self.run_loop()
        disp, _m, kw, _r = self.image_worker.calls[0]
        self.assertEqual(disp.shape, (480, 640, 3))
        self.assertIs(kw["precomp_bgra"], bgra)

    def test_gpu_bgra_is_not_claimed_in_foreground_or_on_the_legacy_bridge(self):
        consumed = []
        gpu_aux = SimpleNamespace(submit=lambda seq, frame: None, consume_ready_bgra=lambda: consumed.append(1))
        self.build([(make_frame(1), 30.0)], preview=(True, False), gpu_aux=gpu_aux)
        self.run_loop()
        self.build([(make_frame(1), 30.0)], preview=(False, False), gpu_aux=gpu_aux, bridge="legacy")
        self.run_loop()
        self.assertEqual(consumed, [])

    def test_paced_silhouette_skips_frames_between_slots(self):
        script = [
            (make_frame(1), 60.0),
            (make_frame(2), 60.0),  # same slot: skipped
            lambda: self.clock.advance(0.04),
            (make_frame(3), 60.0),
        ]
        self.build(script, silhouette_hz=30.0, preview=(False, False))
        self.run_loop()
        self.assertEqual(len(self.image_worker.calls), 2)
        self.assertEqual(self.worker.silhouette_paced_skips, 1)
        self.assertEqual(len(self.names("write_pose_only")), 3)
        self.assertEqual([kw["skip_bgra"] for _f, _m, kw, _r in self.image_worker.calls], [False, False])
        pkts_seq = self.worker._packet_seq
        self.assertEqual(pkts_seq, 3)

    def test_paced_untracked_frames_always_submit(self):
        def result_for(frame):
            return make_result([make_player(1, tracked=False)], 0, primary=None)

        script = [(make_frame(t), 60.0) for t in (1, 2, 3)]
        self.build(script, tracker=FakeTracker(self.trace, result_for), silhouette_hz=30.0)
        self.run_loop()
        self.assertEqual(len(self.image_worker.calls), 3)
        self.assertEqual(self.worker.silhouette_paced_skips, 0)

    def test_hand_details_are_mirrored(self):
        hd = {
            "left": {"state": 3, "conf": 1.7, "index": (100.0, 50.0, 0.5), "pinky": (1.0, 2.0), "thumb": None},
            "right": "bad",
        }

        def result_for(frame):
            return make_result(
                [
                    make_player(1, pixel_hand_details=hd),
                    make_player(2, pixel_hand_details={"left": None}),
                    make_player(3, pixel_hand_details=[1, 2]),
                    make_player(4, tracked=False, pixel_hand_details=hd),
                    None,
                ],
                0b111,
            )

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), max_players=5)
        self.run_loop()
        pkt = self.latest()
        self.assertEqual(pkt.players_hand_details, [{"left": {"state": 3, "conf": 1, "index": (539, 50, 0.5)}}, {}, None, None, None])
        self.assertEqual([p is None for p in pkt.players_px], [False, False, False, True, True])
        self.assertIsInstance(pkt.players_hand_details[0]["left"]["index"][2], float)


class TestPacketAndRefcounts(PoseWorkerHarness):
    def test_packet_buffers_and_pool_reuse(self):
        self.build([(make_frame(t), 30.0) for t in (1, 2, 3)])
        self.run_loop()
        pkt = self.worker._latest_packet
        self.assertEqual(pkt.seq, 3)
        self.assertEqual(pkt._managed_display.refcount, 1)
        self.assertIs(pkt.display_frame, pkt._managed_display.array)
        self.assertEqual(self.worker.get_frame_pool_stats(), (2, 1))
        refs = [r for _f, _m, _kw, r in self.image_worker.calls]
        self.assertEqual(refs, [1, 1, 1])
        slots = self.worker._frame_pool._slots
        self.assertEqual(sorted(s._refcount for s in slots), [0, 1])
        self.assertEqual((pkt.primary_calibrated, pkt.primary_tier), (True, "tier2"))
        self.assertEqual(pkt.kinect_joints, make_player(3).kinect_joints)
        self.assertEqual((pkt.is_tracked, pkt.tracked_mask), (True, 1))
        self.worker.stop()
        self.assertIsNone(self.worker._latest_packet)
        self.assertEqual(sorted(s._refcount for s in slots), [0, 0])

    def test_player_calibration_overrides_the_calibrator(self):
        def result_for(frame):
            return make_result([make_player(1, is_calibrated=False, calibration_tier="tier1")], 1)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for))
        self.run_loop()
        pkt = self.worker._latest_packet
        self.assertEqual((pkt.primary_calibrated, pkt.primary_tier), (False, "tier1"))

    def test_tracker_without_calibrator_kills_the_loop(self):
        tracker = FakeTracker(self.trace)
        del tracker.calibrator
        self.build([(make_frame(1), 30.0)], tracker=tracker)
        self.run_loop()
        self.assertIsInstance(self.worker.last_error, AttributeError)
        self.assertIsNone(self.worker._latest_packet)

    def test_mask_copy_in_foreground_only(self):
        body_mask = np.zeros((240, 320), np.uint8)
        body_mask[1, 1] = 255

        def result_for(frame):
            return make_result([make_player(1)], 1, body_mask=body_mask)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), preview=(True, False))
        self.run_loop()
        submitted = self.image_worker.calls[0][1]
        pkt = self.worker._latest_packet
        self.assertIsNot(pkt.display_mask, submitted)
        self.assertTrue(np.array_equal(pkt.display_mask, submitted))

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), preview=(False, True))
        self.run_loop()
        self.assertIs(self.worker._latest_packet.display_mask, self.image_worker.calls[0][1])

    def test_pending_mask_jobs_use_the_image_worker_display_mask(self):
        buf = ManagedFrameBuffer(np.full((240, 320), 1, np.uint8))  # refcount 1: the image worker's own hold
        jobs = ["job"]

        def result_for(frame):
            return make_result([make_player(1)], 1, pending=jobs)

        iw = FakeImageWorker(self.trace, display_mask_buf=buf)
        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), image_worker=iw)
        self.run_loop()
        _f, mask, kw, _r = iw.calls[0]
        self.assertIsNone(mask)
        self.assertIs(kw["mask_jobs"], jobs)
        pkt = self.worker._latest_packet
        self.assertIs(pkt._managed_mask, buf)
        self.assertIs(pkt.display_mask, buf.array)
        self.assertEqual(buf.refcount, 2)  # worker hold + packet
        self.worker.stop()
        self.assertEqual(buf.refcount, 1)

    def test_pending_mask_jobs_untracked_do_not_retain(self):
        buf = ManagedFrameBuffer(np.full((240, 320), 1, np.uint8))

        def result_for(frame):
            return make_result([make_player(1, tracked=False)], 0, pending=["job"], primary=None)

        iw = FakeImageWorker(self.trace, display_mask_buf=buf)
        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for), image_worker=iw)
        self.run_loop()
        self.assertEqual(self.names("retain_latest_display_mask"), [])
        self.assertIsNone(self.worker._latest_packet.display_mask)


class TestTelemetry(PoseWorkerHarness):
    def _player(self, tag, hand_x):
        p = make_player(tag)
        kj = [(0.0, 0.0, 2.0, 0.9)] * 25
        kj[8] = (0.1, 0.2, 2.0, 0.9)
        kj[9] = (0.2, 0.1, 2.0, 0.9)
        kj[10] = (0.3, 0.0, 2.0, 0.2)
        kj[11] = (hand_x, 0.0, 2.0, 0.1)
        p.kinect_joints = kj
        return p

    def test_samples_and_hand_speed(self):
        self.clock.step = 0.0
        players = {1: self._player(1, 0.4), 2: self._player(2, 0.5)}

        def result_for(frame):
            return make_result([players[frame_tag(frame)]], 1)

        script = [(make_frame(1), 30.0), lambda: self.clock.advance(0.02), (make_frame(2), 25.0)]
        self.build(script, tracker=FakeTracker(self.trace, result_for))
        observed = []
        self.worker.body_observer = lambda t, kj, tracked: observed.append((t, tracked))
        self.run_loop()
        s1, s2 = self.logger.samples
        self.assertEqual(s1["hand_pos"], (0.4, 0.0, 2.0))
        self.assertEqual(s1["shoulder_r"], (0.1, 0.2, 2.0))
        self.assertEqual(s1["elbow_r"], (0.2, 0.1, 2.0))
        self.assertEqual(s1["wrist_r"], (0.3, 0.0, 2.0))
        self.assertEqual(s1["joints_tracked_count"], 23)
        self.assertEqual(s1["missing_joints"], "WristRight|HandRight")
        self.assertEqual(s1["speed_mps"], 0.0)
        self.assertAlmostEqual(s2["speed_mps"], 0.1 / 0.02, places=6)
        self.assertEqual(s2["cam_fps"], 25.0)
        self.assertEqual(
            {k: s1[k] for k in ("source", "song_name", "coach_id", "is_tracked", "ax", "ay", "az", "game_feedback",
                                "gpu_backend", "gpu_preproc_ms", "infer_ms", "coasting")},
            {"source": "camera", "song_name": None, "coach_id": 0, "is_tracked": True, "ax": 0.0, "ay": 0.0,
             "az": 0.0, "game_feedback": "", "gpu_backend": "cpu", "gpu_preproc_ms": 0.5, "infer_ms": 7.0,
             "coasting": False},
        )
        self.assertEqual(s1["ts_ms"], int((1_700_000_000.0 + 100.0) * 1000))
        self.assertEqual(observed, [(100.0, True), (100.02, True)])
        self.assertEqual(self.worker._latest_packet.hand_speed, s2["speed_mps"])
        gpu_logs = [t for t in self.logger.throttled if t[0] == "gpu_telem_periodic"]
        self.assertEqual(len(gpu_logs), 2)
        self.assertEqual(
            gpu_logs[0][1:],
            ("INFO", "GPU-TELEM",
             "backend=cpu, neural=xnnpack, preproc_ema=0.50ms, infer_ema=7.00ms, frames_gpu=0, frames_cpu=3, "
             "fallbacks=0", 15.0),
        )

    def test_hand_speed_needs_a_sample_gap_between_12_and_150_ms(self):
        self.clock.step = 0.0
        players = {t: self._player(t, 0.4 + 0.1 * t) for t in (1, 2, 3)}

        def result_for(frame):
            return make_result([players[frame_tag(frame)]], 1)

        script = [
            (make_frame(1), 30.0),
            lambda: self.clock.advance(0.011),
            (make_frame(2), 30.0),
            lambda: self.clock.advance(0.2),
            (make_frame(3), 30.0),
        ]
        self.build(script, tracker=FakeTracker(self.trace, result_for))
        self.run_loop()
        self.assertEqual([s["speed_mps"] for s in self.logger.samples], [0.0, 0.0, 0.0])

    def test_body_observer_error_skips_the_sample_but_keeps_the_hand_history(self):
        self.clock.step = 0.0
        players = {1: self._player(1, 0.4), 2: self._player(2, 0.5)}

        def result_for(frame):
            return make_result([players[frame_tag(frame)]], 1)

        calls = []

        def observer(t, kj, tracked):
            calls.append(t)
            if len(calls) == 1:
                raise ValueError("observer failed")

        script = [(make_frame(1), 30.0), lambda: self.clock.advance(0.02), (make_frame(2), 30.0)]
        self.build(script, tracker=FakeTracker(self.trace, result_for))
        self.worker.body_observer = observer
        self.run_loop()
        self.assertEqual(len(self.logger.samples), 1)
        self.assertAlmostEqual(self.logger.samples[0]["speed_mps"], 0.1 / 0.02, places=6)
        errs = [t for t in self.logger.throttled if t[0] == "telemetry_cam_err"]
        self.assertEqual(errs, [("telemetry_cam_err", "WARN", "TELEMETRY",
                                 "Camera telemetry sample error: observer failed", None)])
        self.assertEqual(len(self.tracker.cpu_ms), 2)

    def test_track_path_diagnostics_every_15_s_with_two_players(self):
        self.clock.step = 0.0
        tracker = FakeTracker(self.trace)
        tracker.path_diagnostics = lambda: "path=ok"
        iw = FakeImageWorker(self.trace, diagnostics="iw=ok")
        script = [
            (make_frame(1), 30.0),
            lambda: self.clock.advance(15.0),
            (make_frame(2), 30.0),
            lambda: self.clock.advance(5.0),
            (make_frame(3), 30.0),
        ]
        self.build(script, tracker=tracker, image_worker=iw, max_players=2)
        self.run_loop()
        self.assertEqual(self.logger.events, [("INFO", "TRACK-PATH", "path=ok, iw=ok")])

        self.logger.events.clear()
        tracker2 = FakeTracker(self.trace)
        tracker2.path_diagnostics = lambda: "path=ok"
        self.build([(make_frame(1), 30.0), lambda: self.clock.advance(20.0), (make_frame(2), 30.0)],
                   tracker=tracker2, max_players=1)
        self.run_loop()
        self.assertEqual(self.logger.events, [])

    def test_untracked_sample(self):
        def result_for(frame):
            return make_result([], 0, primary=None)

        self.build([(make_frame(1), 30.0)], tracker=FakeTracker(self.trace, result_for))
        self.run_loop()
        s = self.logger.samples[0]
        self.assertEqual((s["hand_pos"], s["joints_tracked_count"], s["missing_joints"], s["is_tracked"]),
                         ((0.0, 0.0, 0.0), 0, "", False))
        pkt = self.worker._latest_packet
        self.assertEqual((pkt.primary_calibrated, pkt.primary_tier), (True, "tier2"))
        self.assertEqual(pkt.players_px, [])


class TestStereoAndCap(PoseWorkerHarness):
    def _stereo_camera_calls(self, eye):
        right = np.full((4, 4, 3), 7, np.uint8)
        left = np.full((4, 4, 3), 9, np.uint8)
        calls = []
        tracker = FakeTracker(self.trace)
        tracker.stereo_mode = "enabled"
        self.build([(make_frame(1), 30.0)], tracker=tracker, ps4_eye=eye)
        cam = self.camera
        cam.read_right_mono = lambda: calls.append("read_right_mono")
        cam.read_left_mono = lambda: calls.append("read_left_mono")
        cam.read_left_eye = lambda mono=False: calls.append(("read_left_eye", mono))
        cam.read_stereo = lambda only_new=True: calls.append(("read_stereo", only_new)) or {
            "right_bgr": right, "left_bgr": left
        }
        self.run_loop()
        return calls, self.names("process_frame_multi")[0][2], right, left

    def test_left_primary_eye_reads_the_right_eye(self):
        calls, secondary, right, _left = self._stereo_camera_calls("left")
        self.assertEqual(calls, ["read_right_mono", ("read_stereo", False)])
        self.assertIs(secondary, right)
        self.assertEqual(self.names("process_frame_multi")[0][3], "left")

    def test_right_primary_eye_reads_the_left_eye(self):
        calls, secondary, _right, left = self._stereo_camera_calls("right")
        self.assertEqual(calls, ["read_left_mono", ("read_left_eye", True), ("read_stereo", False)])
        self.assertIs(secondary, left)

    def test_no_secondary_reads_when_disabled_or_synced(self):
        calls = []
        self.build([(make_frame(1), 30.0)])
        self.camera.read_left_mono = lambda: calls.append("read_left_mono")
        self.run_loop()
        self.assertEqual(calls, [])

        sec = np.zeros((4, 4, 3), np.uint8)
        tracker = FakeTracker(self.trace)
        tracker.stereo_mode = "enabled"
        self.trace.clear()
        self.build([(make_frame(1), 30.0, sec)], tracker=tracker, camera_kw={"synced": True})
        self.camera.read_left_mono = lambda: calls.append("read_left_mono")
        self.run_loop()
        self.assertEqual(calls, [])
        self.assertIs(self.names("process_frame_multi")[0][2], sec)

    def test_capture_ts_is_passed_through(self):
        self.build([(make_frame(1), 30.0)], camera_kw={"capture_ts": 12.5})
        self.run_loop()
        self.assertEqual(self.names("process_frame_multi")[0][4], 12.5)

    def test_capped_out_frame_takes_the_idle_path(self):
        tracker = FakeTracker(self.trace, relay=True)
        script = [
            {"frame": make_frame(1), "ts": 10.0},
            lambda: tracker.jobs[1].future.set_done(),
            {"frame": make_frame(2), "ts": 10.005},  # capped out at 30 Hz
            lambda: self.clock.advance(5.0),
            None,
        ]
        self.build(script, tracker=tracker, relay=True, fps_cap=30.0, stall_s=0.75, camera_kw={"tail_reads": 1})
        self.run_loop()
        self.assertEqual(self.worker.fps_cap_skips, 1)
        self.assertEqual([e[1] for e in self.names("prepare_relay_job")], [1])
        self.assertEqual([e[1] for e in self.names("finalize_relay_job")], [1])
        # The capped read reset the stall timer, then 5 s of silence report the stall once
        self.assertEqual([e[2] for e in self.names("write_pose_only")], [1, 0])

    def test_capped_out_frame_resets_the_stall_timer(self):
        script = [
            {"frame": make_frame(1), "ts": 10.0},
            lambda: self.clock.advance(1.0),
            {"frame": make_frame(2), "ts": 10.005},  # capped out: counts as camera activity
        ]
        self.build(script, fps_cap=30.0, stall_s=0.75)
        self.run_loop()
        self.assertEqual([e[2] for e in self.names("write_pose_only")], [1])
        self.assertEqual(self.worker.fps_cap_skips, 1)


if __name__ == "__main__":
    unittest.main()
