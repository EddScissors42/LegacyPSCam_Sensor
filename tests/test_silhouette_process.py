"""
The "accurate" silhouettes built in a child process (skalitz/engine/silhouette_process.py):
  1. The child gives the same masks as building them in the app's own thread.
  2. compose_mask_jobs sends what it can to a ready process and builds the rest itself.
  3. The image worker starts and stops the process; main.py calls freeze_support() for frozen builds.
  4. close() at any point of the start stops the child and never leaves `ready` without shared memory.
"""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import threading
from types import SimpleNamespace
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from skalitz.engine.player_slot import PlayerFrame, PlayerSlotState, compose_mask_jobs
import skalitz.engine.silhouette_process as silhouette_process
from skalitz.engine.silhouette_process import SilhouetteProcess
from skalitz.vision.body_mask import build_body_mask

REPO = Path(__file__).resolve().parents[1]


def _pose(cx: float):
    pts = [(cx, 0.12)] * 11 + [
        (cx - 0.05, 0.28), (cx + 0.05, 0.28), (cx - 0.10, 0.42), (cx + 0.12, 0.40), (cx - 0.12, 0.55), (cx + 0.16, 0.30),
        (cx - 0.13, 0.58), (cx + 0.17, 0.28), (cx - 0.13, 0.58), (cx + 0.17, 0.28), (cx - 0.13, 0.58), (cx + 0.17, 0.28),
        (cx - 0.03, 0.55), (cx + 0.03, 0.55), (cx - 0.03, 0.72), (cx + 0.03, 0.72), (cx - 0.03, 0.90), (cx + 0.03, 0.90),
        (cx - 0.04, 0.93), (cx + 0.04, 0.93), (cx - 0.02, 0.94), (cx + 0.02, 0.94),
    ]
    return [SimpleNamespace(x=x, y=y, z=0.0, visibility=0.95, presence=0.95) for x, y in pts]


class _Seg:
    def __init__(self, arr):
        self._arr = arr

    def numpy_view(self):
        return self._arr


def _prob(cx_px: int, shape=(300, 480)):
    prob = np.zeros(shape, np.float32)
    cv2.ellipse(prob, (cx_px, shape[0] // 2), (40, 120), 0, 0, 360, 0.9, -1)
    return prob


def _wait_ready(sp: SilhouetteProcess, timeout: float = 60.0) -> bool:
    t0 = time.perf_counter()
    while not sp.ready and not sp._failed and time.perf_counter() - t0 < timeout:
        time.sleep(0.02)
    return sp.ready


class TestSilhouetteProcess(unittest.TestCase):
    def test_child_builds_the_same_masks_as_the_thread(self):
        sp = SilhouetteProcess(max_slots=2)
        sp.start_async()
        try:
            self.assertTrue(_wait_ready(sp), "child process started")
            local = [PlayerSlotState(0), PlayerSlotState(1)]
            rng = np.random.default_rng(3)
            for k in range(4):
                items, refs = [], []
                for i in range(2):
                    prob = _prob(150 + 180 * i + k) + rng.random((300, 480), dtype=np.float32) * 0.2
                    lm, other = _pose(0.3 + 0.4 * i), [_pose(0.7 - 0.4 * i)]
                    bg = (rng.random((240, 320)) > 0.97).astype(np.uint8) * 255
                    refs.append(local[i]._build_player_mask(
                        seg_mask_obj=_Seg(prob), norm_lm=lm, mw=320, mh=240, build_body_mask_fn=build_body_mask,
                        other_norm_lm=other, is_crowded=k % 2 == 0, stereo_bg_mask=bg, segmentation_mode="accurate",
                    ))
                    items.append((i, prob, lm, other, k % 2 == 0, bg))
                got = sp.build(items)
                self.assertIsNotNone(got)
                for ref, mask in zip(refs, got, strict=True):
                    self.assertEqual(mask.shape, (240, 320))
                    self.assertTrue(np.array_equal(ref, mask), "same pixels, including the temporal smoothing")
            self.assertEqual(sp.jobs_done, 4)
            self.assertIsNone(sp.build([(0, None, None, [], False, None)] * 3), "more players than slots")
        finally:
            sp.close()
        self.assertFalse(sp.ready)
        self.assertIsNone(sp.build([(0, _prob(200), _pose(0.4), [], False, None)]), "closed: the caller builds it")

    def test_a_dead_child_falls_back_to_the_thread(self):
        sp = SilhouetteProcess(max_slots=1)
        sp.start_async()
        try:
            self.assertTrue(_wait_ready(sp))
            sp._proc.terminate()
            sp._proc.join(5)
            self.assertIsNone(sp.build([(0, _prob(200), _pose(0.4), [], False, None)]))
            self.assertFalse(sp.ready)
            self.assertEqual(sp.fallbacks, 1)
        finally:
            sp.close()


class _ScriptedConn:
    """Parent end of the pipe: `poll` answers "ready" once the test opens `gate` (or EOF once the child is killed)."""

    def __init__(self, life):
        self.life = life
        self.closed = False
        self.sent = []

    def poll(self, timeout):
        self.life["in_poll"].set()
        self.life["gate"].wait(10)
        return True

    def recv(self):
        if self.life["killed"].is_set():
            raise EOFError
        return ("ready",)

    def send(self, msg):
        self.sent.append(msg)

    def close(self):
        self.closed = True


class _ScriptedProcess:
    def __init__(self, life, hold_start):
        self.life = life
        self.hold_start = hold_start
        self.started = False

    def start(self):
        if self.hold_start:
            self.life["in_start"].set()
            self.life["gate"].wait(10)
        self.started = True

    def is_alive(self):
        return self.started and not self.life["killed"].is_set()

    def terminate(self):
        self.life["killed"].set()

    def join(self, timeout=None):
        pass


class _ScriptedContext:
    """Stands in for mp.get_context("spawn"): no real child, every step under the test's control."""

    def __init__(self, hold_start=False):
        self.life = {k: threading.Event() for k in ("gate", "in_poll", "in_start", "killed")}
        self.hold_start = hold_start
        self.conns, self.procs = [], []

    def Pipe(self, duplex=True):
        conn = _ScriptedConn(self.life)
        self.conns.append(conn)
        return conn, SimpleNamespace(close=lambda: None)

    def Process(self, **_kw):
        proc = _ScriptedProcess(self.life, self.hold_start)
        self.procs.append(proc)
        return proc


class TestCloseWhileStarting(unittest.TestCase):
    """close() from the owner while the helper thread is still starting the child."""

    def _run(self, ctx, wait_event):
        sp = SilhouetteProcess(max_slots=1)
        with mock.patch.object(silhouette_process.mp, "get_context", lambda _method: ctx):
            sp.start_async()
            self.assertTrue(ctx.life[wait_event].wait(10), "the start reached the point under test")
            sp.close()
            ctx.life["gate"].set()
            sp._starter.join(10)
        self.assertFalse(sp._starter.is_alive())
        return sp

    def _assert_all_stopped(self, sp, ctx):
        self.assertFalse(sp.ready, "closed: never ready")
        self.assertIsNone(sp._proc)
        self.assertIsNone(sp._conn)
        self.assertIsNone(sp._shm)
        self.assertIsNone(sp._views)
        self.assertTrue(all(not p.is_alive() for p in ctx.procs), "the child was terminated")
        self.assertTrue(all(c.closed for c in ctx.conns), "the parent end of the pipe was closed")
        self.assertIsNone(sp.build([(0, _prob(200), _pose(0.4), [], False, None)]))

    def test_close_while_waiting_for_ready_stops_the_child(self):
        ctx = _ScriptedContext()
        sp = self._run(ctx, "in_poll")
        self._assert_all_stopped(sp, ctx)

    def test_close_while_the_child_is_being_spawned_stops_it(self):
        ctx = _ScriptedContext(hold_start=True)
        sp = self._run(ctx, "in_start")
        self._assert_all_stopped(sp, ctx)
        self.assertEqual(len(ctx.procs), 1)

    def test_start_after_close_does_nothing(self):
        ctx = _ScriptedContext()
        sp = SilhouetteProcess(max_slots=1)
        sp.close()
        with mock.patch.object(silhouette_process.mp, "get_context", lambda _method: ctx):
            sp.start_async()
            if sp._starter is not None:
                ctx.life["gate"].set()
                sp._starter.join(10)
        self.assertEqual(ctx.procs, [], "no child is spawned once closed")
        self.assertFalse(sp.ready)
        self.assertIsNone(sp._shm)

    def test_double_close_after_a_normal_start(self):
        ctx = _ScriptedContext()
        ctx.life["gate"].set()
        sp = SilhouetteProcess(max_slots=1)
        with mock.patch.object(silhouette_process.mp, "get_context", lambda _method: ctx):
            sp.start_async()
            sp._starter.join(10)
        self.assertTrue(sp.ready)
        self.assertIsNotNone(sp._shm)
        closers = [threading.Thread(target=sp.close) for _ in range(2)]
        for t in closers:
            t.start()
        for t in closers:
            t.join(10)
        sp.close()
        self.assertEqual(ctx.conns[0].sent, [None], "the ready child is asked to exit once")
        self._assert_all_stopped(sp, ctx)

    def test_close_before_the_real_child_reads_ready_stops_it(self):
        real = mp.get_context("spawn")
        in_poll, gate, procs = threading.Event(), threading.Event(), []

        class _Conn:
            def __init__(self, conn):
                self._conn = conn

            def poll(self, timeout):
                ok = self._conn.poll(timeout)  # the child has mapped the shared memory and said "ready"
                in_poll.set()
                gate.wait(30)
                return ok

            def __getattr__(self, name):
                return getattr(self._conn, name)

        class _Ctx:
            def Pipe(self, duplex=True):
                a, b = real.Pipe(duplex=duplex)
                return _Conn(a), b

            def Process(self, **kw):
                procs.append(real.Process(**kw))
                return procs[-1]

        sp = SilhouetteProcess(max_slots=1)
        try:
            with mock.patch.object(silhouette_process.mp, "get_context", lambda _method: _Ctx()):
                sp.start_async()
                self.assertTrue(in_poll.wait(60), "the child said ready")
                sp.close()
                gate.set()
                sp._starter.join(30)
            self.assertFalse(sp.ready)
            self.assertIsNone(sp._shm)
            procs[0].join(5)
            self.assertFalse(procs[0].is_alive(), "no orphan child")
        finally:
            gate.set()
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(5)
            sp.close()


class _FakeProcess:
    ready = True

    def __init__(self, answer=True):
        self.answer = answer
        self.calls = []

    def build(self, items):
        self.calls.append(items)
        if not self.answer:
            return None
        return [np.full((240, 320), 255, np.uint8) for _ in items]


class TestComposeWithProcess(unittest.TestCase):
    def _job(self, slot_idx, mode="accurate", seg=True):
        slot = PlayerSlotState(slot_idx)
        pf = PlayerFrame(slot_index=slot_idx, tracked=True)
        args = (_Seg(_prob(160, (240, 320))) if seg else None, _pose(0.5), 320, 240, build_body_mask, None, False, None, mode)
        return slot, pf, args

    def test_accurate_jobs_go_to_the_process_and_the_rest_stay_here(self):
        proc = _FakeProcess()
        jobs = [self._job(0), self._job(1, mode="geometric")]
        mask = compose_mask_jobs(jobs, silhouette_process=proc)
        self.assertEqual(len(proc.calls), 1)
        self.assertEqual([item[0] for item in proc.calls[0]], [0], "only the accurate job is sent")
        self.assertTrue((jobs[0][1].body_mask == 255).all())
        self.assertIsNotNone(jobs[0][0].person_lock.coasting.last_mask)
        self.assertIsNotNone(jobs[1][1].body_mask, "the geometric one was built here")
        self.assertEqual(int((mask == 1).sum()), 320 * 240 - int((jobs[1][1].body_mask >= 64).sum()))

    def test_no_answer_builds_everything_here(self):
        proc = _FakeProcess(answer=False)
        jobs = [self._job(0)]
        compose_mask_jobs(jobs, silhouette_process=proc)
        self.assertEqual(len(proc.calls), 1)
        self.assertIsNotNone(jobs[0][1].body_mask)
        self.assertFalse((jobs[0][1].body_mask == 255).all(), "built from the probability map, not the fake")


class TestWiring(unittest.TestCase):
    def test_image_worker_starts_and_stops_the_process(self):
        from skalitz.engine.async_pipeline import AsyncBridgeImageWorker

        worker = AsyncBridgeImageWorker(SimpleNamespace(), silhouette_process=True, max_players=2)
        worker.start()
        try:
            self.assertTrue(_wait_ready(worker._sil_proc))
            self.assertIn("sil_proc=ready", worker.diagnostics())
        finally:
            worker.stop()
        self.assertFalse(worker._sil_proc.ready)
        self.assertIsNone(AsyncBridgeImageWorker(SimpleNamespace())._sil_proc, "off unless asked")

    def test_main_calls_freeze_support_before_run(self):
        text = (REPO / "main.py").read_text(encoding="utf-8")
        tail = text[text.index('if __name__ == "__main__":'):]
        self.assertLess(tail.index("freeze_support()"), tail.index("run()"))

    def test_session_turns_it_on_by_default(self):
        text = (REPO / "sensor" / "tracking_session.py").read_text(encoding="utf-8")
        self.assertIn('silhouette_process=bool(config.get("silhouette_process_enabled", True))', text)


if __name__ == "__main__":
    unittest.main()
