"""
The "accurate" silhouettes built in a child process (skalitz/engine/silhouette_process.py):
  1. The child gives the same masks as building them in the app's own thread.
  2. compose_mask_jobs sends what it can to a ready process and builds the rest itself.
  3. The image worker starts and stops the process; main.py calls freeze_support() for frozen builds.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time
import unittest

import cv2
import numpy as np

from skalitz.engine.player_slot import PlayerFrame, PlayerSlotState, compose_mask_jobs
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
