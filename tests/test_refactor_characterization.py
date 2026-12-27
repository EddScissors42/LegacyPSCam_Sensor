"""
Characterization (golden) traces of SkalitzTracker, written before the tracker refactor
(process_frame_multi crop branches, _finalize_detections and _admit_for_game split into named steps).

Every scenario drives the real tracker under the default config (sensor.config_manager.DEFAULT_CONFIG)
with a scripted fake backend and a fake perf_counter clock (one fixed reading per frame), and records,
per frame: tracked_mask, active_count, per-player (slot, tracked, coasting, rounded kinect_joints), the
frames_* path counters, _path_counts, the crop-lane state (_parallel_2p_partial_streak,
_parallel_2p_miss_cooldown, _slot_stage_rois, _slot_roi_oversize), _stereo_frame_seq, warm_reacquires,
_pipeline_latency_ms_ema, the game-slot map, the admission state and which backend methods ran.
The trace is pinned by its SHA-256 digest; a few readable totals are pinned next to it.

A digest that changes means the tracker's behavior changed. If that change is intended, regenerate the
digests with LEGACYPSCAM_PRINT_GOLDEN=1 and say so in the commit.

Also here: the pose-first `on_pose_ready` contract, the once-per-frame stereo rectification, per-frame
traces of the game admission (_admit_for_game) on scripted 4P scenes, and the host contract of the three
tracker mixins (every annotated name is set by SkalitzTracker.__init__, every listed host method exists).
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import sys
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set
from unittest import mock

import numpy as np

from sensor.config_manager import DEFAULT_CONFIG
from skalitz.engine import tracker as tracker_mod
from skalitz.engine.crop_scheduler import TrackerCropSchedulerMixin
from skalitz.engine.game_slots import TrackerGameSlotsMixin
from skalitz.engine.gpu_accelerator import GPUAccelerator
from skalitz.engine.player_slot import PlayerFrame, PlayerSlotState
from skalitz.engine.second_player_probe import TrackerProbeAndIdleMixin
from skalitz.engine.tracker import SkalitzTracker
from skalitz.types import RawPoseDetection

FPS = 30.0
FRAME_W, FRAME_H = 640, 400
_PRINT_GOLDEN = os.environ.get("LEGACYPSCAM_PRINT_GOLDEN", "").strip() == "1"


# ---------------------------------------------------------------------------
# Scripted world: dancers, landmarks, frames, clock and backend
# ---------------------------------------------------------------------------
def _lm(x: float, y: float, z: float = 0.0, vis: float = 0.95) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z, visibility=vis, presence=vis)


def _person(cx: float, t: float, *, swing: float = 0.05, cy: float = 0.50, sh_half: float = 0.045) -> List[Any]:
    """33 plausible normalized landmarks centred at (cx, cy); the wrists swing with amplitude `swing`."""
    s = swing * math.sin(2.0 * math.pi * 1.5 * t)
    lms = [_lm(cx, cy) for _ in range(33)]
    lms[0] = _lm(cx, cy - 0.24, -0.05)
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        lms[k] = _lm(cx + (0.01 if k % 2 else -0.01), cy - 0.25)
    lms[11] = _lm(cx - sh_half, cy - 0.14)
    lms[12] = _lm(cx + sh_half, cy - 0.14)
    lms[13] = _lm(cx - sh_half * 1.4, cy - 0.04 - 0.5 * s)
    lms[14] = _lm(cx + sh_half * 1.4, cy - 0.04 + 0.5 * s)
    lms[15] = _lm(cx - sh_half * 1.6 + s, cy + 0.05 - s)
    lms[16] = _lm(cx + sh_half * 1.6 - s, cy + 0.05 + s)
    for k, side in ((17, -1), (18, 1), (19, -1), (20, 1), (21, -1), (22, 1)):
        w = lms[15] if side < 0 else lms[16]
        lms[k] = _lm(w.x + 0.005 * side, w.y + 0.01)
    lms[23] = _lm(cx - sh_half * 0.7, cy + 0.08)
    lms[24] = _lm(cx + sh_half * 0.7, cy + 0.08)
    lms[25] = _lm(cx - sh_half * 0.7, cy + 0.24)
    lms[26] = _lm(cx + sh_half * 0.7, cy + 0.24)
    lms[27] = _lm(cx - sh_half * 0.7, cy + 0.38)
    lms[28] = _lm(cx + sh_half * 0.7, cy + 0.38)
    lms[29] = _lm(cx - sh_half * 0.7, cy + 0.40)
    lms[30] = _lm(cx + sh_half * 0.7, cy + 0.40)
    lms[31] = _lm(cx - sh_half * 0.9, cy + 0.41)
    lms[32] = _lm(cx + sh_half * 0.9, cy + 0.41)
    return lms


def _world(t: float, swing: float) -> List[Any]:
    """33 metric world landmarks of a ~1.7 m dancer (the arms follow the same swing)."""
    s = 4.0 * swing * math.sin(2.0 * math.pi * 1.5 * t)
    w = [_lm(0.0, 0.0) for _ in range(33)]
    w[0] = _lm(0.0, -0.65, -0.05)
    w[11], w[12] = _lm(-0.18, -0.42), _lm(0.18, -0.42)
    w[13], w[14] = _lm(-0.30, -0.18 - 0.5 * s), _lm(0.30, -0.18 + 0.5 * s)
    w[15], w[16] = _lm(-0.38 + s, 0.05 - s), _lm(0.38 - s, 0.05 + s)
    for k, side in ((17, -1), (18, 1), (19, -1), (20, 1), (21, -1), (22, 1)):
        p = w[15] if side < 0 else w[16]
        w[k] = _lm(p.x + 0.02 * side, p.y + 0.04)
    w[23], w[24] = _lm(-0.12, 0.0), _lm(0.12, 0.0)
    w[25], w[26] = _lm(-0.12, 0.42), _lm(0.12, 0.42)
    w[27], w[28] = _lm(-0.12, 0.82), _lm(0.12, 0.82)
    w[29], w[30] = _lm(-0.12, 0.86), _lm(0.12, 0.86)
    w[31], w[32] = _lm(-0.14, 0.88), _lm(0.14, 0.88)
    return w


class _Dancer:
    def __init__(
        self, cx: float, *, swing: float = 0.05, color=(40, 160, 220), drift: float = 0.0, sh_half: float = 0.045
    ) -> None:
        self.cx0 = cx
        self.swing = swing
        self.sh_half = sh_half
        self.color = color
        self.drift = drift

    def cx(self, t: float) -> float:
        return self.cx0 + self.drift * math.sin(2.0 * math.pi * 0.25 * t)


def _draw_frame(dancers: List[_Dancer], t: float) -> np.ndarray:
    frame = np.empty((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:] = (70, 80, 90)
    frame[:, :, 2] = np.linspace(40, 120, FRAME_W, dtype=np.uint8)[None, :]
    for d in dancers:
        cx = d.cx(t)
        x0, x1 = int((cx - 0.07) * FRAME_W), int((cx + 0.07) * FRAME_W)
        y0, y1 = int(0.26 * FRAME_H), int(0.92 * FRAME_H)
        frame[y0:y1, max(0, x0):min(FRAME_W, x1)] = d.color
    return frame


class _FakeClock:
    """time.perf_counter replacement: one fixed reading per frame, advanced by the scenario."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _ScriptedBackend:
    """
    Fake PoseBackend. `people` holds the dancers in view this frame; `miss_plan` maps a crop call number
    (0-based) to the box positions that come back empty; `calls` records every backend call.
    """

    name = "scripted_characterization"
    relay_worker_count = 2

    def __init__(self, *, supports_bgr_crops: bool = True, pipelined: bool = False, probe: bool = False) -> None:
        self.supports_bgr_crops = supports_bgr_crops
        self.people: List[_Dancer] = []
        self.t = 0.0
        self.miss_plan: Dict[int, Set[int]] = {}
        self.crop_call_no = 0
        self.calls: List[tuple] = []
        if pipelined:
            self.submit_video_crops = self._submit_video_crops
        if probe:
            self.submit_second_player_probe = self._submit_probe

    # --- detections -------------------------------------------------------
    def _dets(self) -> List[RawPoseDetection]:
        return [
            RawPoseDetection(
                world_landmarks=_world(self.t, d.swing),
                norm_landmarks=_person(d.cx(self.t), self.t, swing=d.swing, sh_half=d.sh_half),
                segmentation_mask=None,
            )
            for d in self.people
        ]

    def detect_video(self, image, timestamp_ms):
        self.calls.append(("detect_video", int(timestamp_ms), tuple(image.shape)))
        return self._dets()

    def detect_video_crops(self, image, timestamp_ms, crop_boxes, *, max_crop_w=256, src_is_bgr=False, slot_indices=None):
        call_no = self.crop_call_no
        self.crop_call_no += 1
        self.calls.append((
            "detect_video_crops", int(timestamp_ms), len(crop_boxes), bool(src_is_bgr),
            None if slot_indices is None else tuple(slot_indices), call_no,
        ))
        return self._crops(crop_boxes, call_no)

    def _crops(self, crop_boxes, call_no: int):
        misses = self.miss_plan.get(call_no, set())
        out = []
        for k, box in enumerate(crop_boxes):
            x0, y0, x1, y1 = box
            hit = None
            for d in self.people:
                cx = d.cx(self.t)
                if x0 <= cx <= x1:
                    hit = d
                    break
            if k in misses or hit is None:
                out.append((None, box))
                continue
            full = _person(hit.cx(self.t), self.t, swing=hit.swing, sh_half=hit.sh_half)
            bw, bh = max(1e-4, x1 - x0), max(1e-4, y1 - y0)
            local = [_lm((p.x - x0) / bw, (p.y - y0) / bh, p.z, p.visibility) for p in full]
            out.append((RawPoseDetection(world_landmarks=_world(self.t, hit.swing), norm_landmarks=local,
                                         segmentation_mask=None), box))
        return out

    # --- pipelined relay ----------------------------------------------------
    def submit_video_relay(self, image, timestamp_ms):
        self.calls.append(("submit_video_relay", int(timestamp_ms), tuple(image.shape)))
        fut: Future = Future()
        fut.set_result((self._dets(), 1.5))
        return fut

    def _submit_video_crops(self, frame_bgr, timestamp_ms, boxes, lane, max_crop_w=256):
        call_no = self.crop_call_no
        self.crop_call_no += 1
        self.calls.append(("submit_video_crops", int(timestamp_ms), len(boxes), int(lane), call_no))
        fut: Future = Future()
        fut.set_result((self._crops(boxes, call_no), 2.0))
        return fut

    def _submit_probe(self, image, timestamp_ms):
        """The newcomer probe sees everyone in view (the tracker keeps only who stands apart)."""
        self.calls.append(("submit_second_player_probe", int(timestamp_ms)))
        fut: Future = Future()
        fut.set_result(self._dets())
        return fut

    def reconfigure(self, **_kw) -> None:
        self.calls.append(("reconfigure",))

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Trace recording
# ---------------------------------------------------------------------------
def _r(v: Optional[float], nd: int = 4) -> Optional[float]:
    return None if v is None else round(float(v), nd)


def _player_row(pf: Optional[PlayerFrame]) -> Any:
    if pf is None:
        return None
    joints = None if pf.kinect_joints is None else tuple(tuple(_r(c) for c in j) for j in pf.kinect_joints)
    return (pf.slot_index, bool(pf.tracked), bool(pf.coasting), joints)


def _mask_digest(mask: Optional[np.ndarray]) -> Optional[str]:
    if mask is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()[:16]


def _admission_rows(tr: SkalitzTracker) -> tuple:
    return tuple(
        (bool(a["in_game"]), bool(a["held"]), _r(a["last_active"]), _r(a["shadow_t"]))
        for a in tr._admission[: tr.max_players]
    )


def _frame_row(tr: SkalitzTracker, res: Any, backend: _ScriptedBackend, n_calls_before: int) -> tuple:
    return (
        int(res.tracked_mask),
        int(res.active_count),
        tuple(_player_row(p) for p in res.players),
        _mask_digest(res.player_index_mask),
        None if res.pending_mask_jobs is None else len(res.pending_mask_jobs),
        (tr.frames_fullframe, tr.frames_parallel_2p, tr.frames_checkerboard_4p, tr.frames_relay_1p),
        tuple(sorted(tr._path_counts.items())),
        tr._parallel_2p_partial_streak,
        tr._parallel_2p_miss_cooldown,
        tuple(None if b is None else tuple(_r(v) for v in b) for b in tr._slot_stage_rois),
        tuple(tr._slot_roi_oversize),
        tr._stereo_frame_seq,
        tr.warm_reacquires,
        _r(tr._pipeline_latency_ms_ema),
        tuple(sorted(tr._game_slot_of.items())),
        _admission_rows(tr),
        tuple(c[0] if c[0] != "detect_video_crops" else c[:5] for c in backend.calls[n_calls_before:]),
    )


def _digest(rows: List[tuple]) -> str:
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()


def _default_cfg(**overrides) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg


class _CharacterizationBase(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = _FakeClock()
        patches = [
            mock.patch("time.perf_counter", self.clock),
            # The CPU preprocessing path, whatever an earlier test configured on the process-wide accelerator
            mock.patch.object(GPUAccelerator, "is_opencl_active", new_callable=mock.PropertyMock, return_value=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _make(self, max_players: int, backend: _ScriptedBackend, **cfg) -> SkalitzTracker:
        tr = SkalitzTracker(max_players=max_players, backend=backend, cfg=_default_cfg(max_players=max_players, **cfg))
        self.addCleanup(tr.close)
        return tr

    def _run(
        self,
        tr: SkalitzTracker,
        backend: _ScriptedBackend,
        script: List[List[_Dancer]],
        *,
        relay: bool = False,
        stereo: bool = False,
        **kw,
    ) -> List[tuple]:
        rows = []
        for f, people in enumerate(script):
            t = f / FPS
            self.clock.now = 1000.0 + t
            backend.people, backend.t = people, t
            frame = _draw_frame(people, t)
            left = np.roll(frame, -6, axis=1) if stereo else None
            n0 = len(backend.calls)
            capture_ts = self.clock.now - 0.012
            res = None
            if relay:
                job = tr.prepare_relay_job(frame, frame_left=left, capture_ts=capture_ts)
                if job is not None:
                    res = tr.finalize_relay_job(job, **kw)
            if res is None:
                res = tr.process_frame_multi(frame, frame_left=left, capture_ts=capture_ts, **kw)
            rows.append(_frame_row(tr, res, backend, n0))
        return rows

    def _check(self, name: str, rows: List[tuple], golden: str) -> None:
        got = _digest(rows)
        if _PRINT_GOLDEN:
            print(f"\nGOLDEN {name}: {got}")
        self.assertEqual(got, golden, f"golden trace '{name}' changed")


def _counts(rows: List[tuple]) -> tuple:
    """(frames_fullframe, frames_parallel_2p, frames_checkerboard_4p, frames_relay_1p) after the last frame."""
    return rows[-1][5]


def _masks(rows: List[tuple]) -> str:
    """tracked_mask of every frame, one hex digit each."""
    return "".join(format(r[0], "x") for r in rows)


def _calls(rows: List[tuple]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        for c in r[16]:
            key = c if isinstance(c, str) else c[0]
            out[key] = out.get(key, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Scenarios (module level so a scratch script can print their traces)
# ---------------------------------------------------------------------------
_BLUE, _ORANGE, _GREEN, _PINK = (220, 120, 40), (40, 140, 240), (60, 200, 80), (200, 80, 220)


def scenario_one_player(case: "_CharacterizationBase", *, relay: bool = False, **cfg) -> List[tuple]:
    """
    1P: a dancer for 120 frames, nobody for 30, then back near the old spot for 60, turned sideways (narrow
    shoulders, refused by the strict empty-room gate). With the dancer lock on (default) the slot stays
    locked, so the room never counts as empty; with it off the warm re-acquisition picks them up.
    """
    backend = _ScriptedBackend()
    tr = case._make(1, backend, **cfg)
    a, b = _Dancer(0.50, drift=0.02, color=_BLUE), _Dancer(0.53, drift=0.02, color=_BLUE, sh_half=0.021)
    return case._run(tr, backend, [[a]] * 120 + [[]] * 30 + [[b]] * 60, relay=relay)


def scenario_one_player_idle(case: "_CharacterizationBase") -> List[tuple]:
    """1P: an empty, still room long enough for idle mode, then a dancer walks in and stops."""
    backend = _ScriptedBackend()
    tr = case._make(1, backend)
    walk_in = [[_Dancer(0.15 + 0.02 * k, color=_BLUE)] for k in range(15)]
    return case._run(tr, backend, [[]] * 215 + walk_in + [[_Dancer(0.43, color=_BLUE)]] * 20)


def _two_player_script() -> List[List[_Dancer]]:
    a = _Dancer(0.28, swing=0.06, drift=0.01, color=_BLUE)
    b = _Dancer(0.72, swing=0.07, drift=0.01, color=_ORANGE)
    return [[a, b]] * 100 + [[a]] * 15 + [[a, b]] * 35


def scenario_two_player_crops(case: "_CharacterizationBase", *, bgr: bool) -> List[tuple]:
    """
    2P crops: two separated dancers; crop call 20 misses P2 (partial branch), the next crop call misses P2
    again (second partial miss -> full fallback), call 40 misses both; P2 leaves for 15 frames and returns.
    """
    backend = _ScriptedBackend(supports_bgr_crops=bgr)
    backend.miss_plan = {20: {1}, 21: {1}, 40: {0, 1}}
    tr = case._make(2, backend)
    return case._run(tr, backend, _two_player_script())


def scenario_two_player_pipelined(case: "_CharacterizationBase") -> List[tuple]:
    """2P relay path: pipelined duo crop jobs (_prepare_duo_crop_job / _remap_duo_crops) with one missed crop."""
    backend = _ScriptedBackend(pipelined=True)
    backend.miss_plan = {15: {0}, 50: {0, 1}}
    tr = case._make(2, backend)
    return case._run(tr, backend, _two_player_script(), relay=True)


def scenario_four_player_checkerboard(case: "_CharacterizationBase", *, bgr: bool = True) -> List[tuple]:
    """
    4P: four dancers, joining the game one by one as they dance; crop call 10 misses one box (cooldown only),
    crop calls 25 and 100 miss both (lane reset). `bgr=False`: RGB crops cut from the inference buffer.
    """
    backend = _ScriptedBackend(supports_bgr_crops=bgr)
    backend.miss_plan = {10: {1}, 25: {0, 1}, 100: {0, 1}}
    tr = case._make(4, backend)
    people = [
        _Dancer(0.14, swing=0.05, color=_BLUE),
        _Dancer(0.38, swing=0.06, color=_ORANGE),
        _Dancer(0.62, swing=0.07, color=_GREEN),
        _Dancer(0.86, swing=0.08, color=_PINK),
    ]
    return case._run(tr, backend, [people] * 150)


def scenario_four_player_seed(case: "_CharacterizationBase") -> List[tuple]:
    """4P: three dancers, then a fourth joins; the probe seeds the newcomer and the seed crops acquire them."""
    backend = _ScriptedBackend(probe=True)
    tr = case._make(4, backend)
    three = [
        _Dancer(0.14, swing=0.05, color=_BLUE),
        _Dancer(0.40, swing=0.06, color=_ORANGE),
        _Dancer(0.66, swing=0.07, color=_GREEN),
    ]
    four = three + [_Dancer(0.88, swing=0.08, color=_PINK)]
    return case._run(tr, backend, [three] * 40 + [four] * 50)


def scenario_one_player_stereo(case: "_CharacterizationBase") -> List[tuple]:
    """1P stereo: frame_left given (sparse_metric), a dancer for 20 frames, nobody for 5, back for 5."""
    backend = _ScriptedBackend()
    tr = case._make(1, backend)
    a = _Dancer(0.50, color=_BLUE)
    return case._run(tr, backend, [[a]] * 20 + [[]] * 5 + [[a]] * 5, stereo=True)


def scenario_two_player_masks(case: "_CharacterizationBase", **kw) -> List[tuple]:
    """2P, 30 frames, with the mask built inline, deferred behind on_pose_ready, or offloaded as jobs."""
    backend = _ScriptedBackend()
    tr = case._make(2, backend)
    return case._run(tr, backend, _two_player_script()[:30], **kw)


# ---------------------------------------------------------------------------
# Golden traces (regenerate with LEGACYPSCAM_PRINT_GOLDEN=1 only for an intended behavior change)
# ---------------------------------------------------------------------------
_GOLDEN = {
    "one_player": "7b250a3daeeb63e282f59277090c5b5910b04cd52a0a9285157502d5c7ff9fce",
    "one_player_relay": "815224be101197bdc51022ce80ba2bb54f9d393d916a867ac9beb22817e8c04d",
    "one_player_warm_reacquire": "87c65009621a8bb839377e5a0eaa962db1ecfa6587fe96767238831c05eb7c3d",
    "one_player_idle": "c30ca8a1bc0d260af46530a15ecfdacc5053abdb806260f7fba5968f7ca822ac",
    "two_player_bgr_crops": "5c4587e205530593accdf1723a386c10656e49ef1dc7fa4188387dda6c2a7213",
    "two_player_rgb_crops": "1c040655e0592f6c7e16838f91f691b93733071b73f509e7317a6a42b783141e",
    "two_player_pipelined": "5afc74634aa49f060426a7ae88c46b3b1bb4185e52a5eb21b87dfafd7724ccf6",
    "four_player_checkerboard": "37964495ad97f7f230f34b1fe789c19e029f0592caa7be12c4bbed5780d23e61",
    "four_player_checkerboard_rgb": "815469b8d14d7e3d3cdca0367112a3fae9013b8f6fdea22e6e14217463e3223b",
    "four_player_seed": "e00a02233bd8d4f16a0dfd201e3c5ce2d1d9e195e4f758ab9375157e26122e3c",
    "one_player_stereo": "0a483a21eb7cd53a922f215f3216a97498b6b0fc8b80799fb925a793d9df78bf",
    "two_player_masks_inline": "678d759a3e1a8e0c94fe714db0b87bd6c632d9e67183c49286be5d1c357b0679",
    "two_player_masks_pose_ready": "5ef93716c133da13ceecc4f6a35b351ad5352d4be523c8919886888ccc95e828",
    "two_player_masks_offload": "70019cd26b8c699a84800811e9c1a9d9bc05466c6d4a7638a0b88ed9a3d1e20b",
}


class TestTrackerGoldenTraces(_CharacterizationBase):
    def test_one_player_present_absent_and_back(self):
        rows = scenario_one_player(self)
        self.clock.now = 1000.0
        self.assertEqual(rows, scenario_one_player(self), "the same script on a fresh tracker gives the same trace")
        self.assertEqual(_counts(rows), (210, 0, 0, 0))
        self.assertEqual(_calls(rows), {"detect_video": 210})
        self._check("one_player", rows, _GOLDEN["one_player"])

    def test_one_player_relay(self):
        rows = scenario_one_player(self, relay=True)
        self.assertEqual(_counts(rows), (210, 0, 0, 210))
        self.assertEqual(_calls(rows), {"submit_video_relay": 210})
        self._check("one_player_relay", rows, _GOLDEN["one_player_relay"])

    def test_one_player_warm_reacquire(self):
        rows = scenario_one_player(self, dancer_lock_enabled=False)
        self.assertEqual(rows[-1][12], 1, "warm_reacquires")
        self._check("one_player_warm_reacquire", rows, _GOLDEN["one_player_warm_reacquire"])

    def test_one_player_idle_room(self):
        rows = scenario_one_player_idle(self)
        self.assertEqual(_counts(rows), (220, 0, 0, 0), "skipped idle frames count on no path")
        self.assertEqual(dict(rows[-1][6])["idle_skips"], 30)
        self._check("one_player_idle", rows, _GOLDEN["one_player_idle"])

    def test_two_player_bgr_crops(self):
        rows = scenario_two_player_crops(self, bgr=True)
        self.assertEqual(_counts(rows), (29, 121, 0, 0))
        self.assertEqual(_calls(rows), {"detect_video": 29, "detect_video_crops": 136})
        self.assertTrue(all(c[3] for r in rows for c in r[16] if not isinstance(c, str)), "BGR crops")
        self._check("two_player_bgr_crops", rows, _GOLDEN["two_player_bgr_crops"])

    def test_two_player_rgb_crops(self):
        rows = scenario_two_player_crops(self, bgr=False)
        self.assertEqual(_counts(rows), (29, 121, 0, 0))
        self.assertEqual(_calls(rows), {"detect_video": 29, "detect_video_crops": 136})
        self.assertFalse(any(c[3] for r in rows for c in r[16] if not isinstance(c, str)), "RGB crops")
        self._check("two_player_rgb_crops", rows, _GOLDEN["two_player_rgb_crops"])

    def test_two_player_pipelined(self):
        rows = scenario_two_player_pipelined(self)
        self.assertEqual(_counts(rows), (22, 128, 0, 1))
        self.assertEqual(
            _calls(rows),
            {"submit_video_relay": 1, "submit_video_crops": 128, "detect_video": 21, "detect_video_crops": 11},
        )
        self._check("two_player_pipelined", rows, _GOLDEN["two_player_pipelined"])

    def test_four_player_checkerboard(self):
        rows = scenario_four_player_checkerboard(self)
        # Each crop miss gives 4 full-picture frames (the cooldown counts down once per frame). After the
        # lane reset at crop call 25 the boxes are rebuilt while the arms are out and overlap past
        # CB_CROSSOVER_IOU (or hold a neighbour's shoulders): that crossover is decided per frame (the
        # crossing boxes start over), so the scene goes back to the checkerboard once the arms come back in.
        self.assertEqual(_counts(rows), (22, 0, 128, 0))
        self.assertEqual(_calls(rows), {"detect_video": 22, "detect_video_crops": 130})
        self.assertGreater(rows[-1][5][2], rows[-2][5][2], "back on the checkerboard at the end of the scene")
        self._check("four_player_checkerboard", rows, _GOLDEN["four_player_checkerboard"])

    def test_four_player_checkerboard_rgb(self):
        rows = scenario_four_player_checkerboard(self, bgr=False)
        self.assertEqual(_counts(rows), (22, 0, 128, 0))
        self.assertGreater(rows[-1][5][2], rows[-2][5][2], "back on the checkerboard at the end of the scene")
        self.assertFalse(any(c[3] for r in rows for c in r[16] if not isinstance(c, str)), "RGB crops")
        self._check("four_player_checkerboard_rgb", rows, _GOLDEN["four_player_checkerboard_rgb"])

    def test_four_player_seed(self):
        rows = scenario_four_player_seed(self)
        # The newcomer's first box crosses over its neighbour's: decided per frame, not frozen for the scene
        self.assertEqual(_counts(rows), (12, 1, 77, 0))
        self.assertGreater(rows[-1][5][2], rows[-2][5][2], "back on the checkerboard at the end of the scene")
        self.assertEqual(dict(rows[-1][6]).get("seed"), 1)
        self._check("four_player_seed", rows, _GOLDEN["four_player_seed"])

    def test_one_player_stereo(self):
        rows = scenario_one_player_stereo(self)
        self.assertEqual(rows[-1][11], 25, "_stereo_frame_seq: one per frame with a detection")
        self._check("one_player_stereo", rows, _GOLDEN["one_player_stereo"])

    def test_two_player_mask_modes(self):
        inline = scenario_two_player_masks(self)
        self._check("two_player_masks_inline", inline, _GOLDEN["two_player_masks_inline"])
        pose_ready = scenario_two_player_masks(self, on_pose_ready=lambda players, mask: None)
        self._check("two_player_masks_pose_ready", pose_ready, _GOLDEN["two_player_masks_pose_ready"])
        offload = scenario_two_player_masks(self, offload_mask=True)
        self._check("two_player_masks_offload", offload, _GOLDEN["two_player_masks_offload"])


class TestIdleEntryConfirmation(_CharacterizationBase):
    """Idle mode must not starve the entry confirmation of someone who walks in and stands still."""

    def _idle_then(self, people_after: List[List[_Dancer]]) -> List[tuple]:
        backend = _ScriptedBackend()
        tr = self._make(1, backend)
        return self._run(tr, backend, [[]] * 215 + people_after)

    def test_a_still_newcomer_is_taken_after_the_entry_confirmation(self):
        rows = self._idle_then([[_Dancer(0.43, swing=0.0, color=_BLUE)]] * 30)
        tracked = [i - 215 for i, r in enumerate(rows) if i >= 215 and r[0]]
        self.assertTrue(tracked, "a dancer standing still in an idle room was never tracked")
        self.assertEqual(tracked[0], int(DEFAULT_CONFIG.get("entry_confirm_frames", 4)) - 1)

    def test_a_one_frame_false_hit_goes_back_to_idle_searches(self):
        rows = self._idle_then([[_Dancer(0.43, swing=0.0, color=_BLUE)]] + [[]] * 60)
        self.assertFalse(any(r[0] for r in rows[215:]))
        skips_end = dict(rows[-1][6])["idle_skips"]
        skips_hit = dict(rows[216][6])["idle_skips"]
        self.assertGreater(skips_end - skips_hit, 40, "idle searches resume at idle_detect_hz after a lone hit")


class TestPoseReadyContract(_CharacterizationBase):
    """
    The pose-first IPC hook: `on_pose_ready(players, tracked_mask)` runs synchronously on the calling
    thread, before any 320x240 mask is built or detached, and an exception inside it is swallowed.
    The pose worker relies on that: a raising hook leaves its published flag False and the late write runs.
    """

    def _spy_masks(self, events: List[str]) -> None:
        orig_compose = tracker_mod.compose_player_index_mask
        orig_finalize = PlayerSlotState.finalize_deferred_mask
        orig_take = PlayerSlotState.take_deferred_mask_job

        def compose(*a, **kw):
            events.append("compose_index_mask")
            return orig_compose(*a, **kw)

        def finalize(slot, pf):
            events.append("finalize_deferred_mask")
            return orig_finalize(slot, pf)

        def take(slot, pf):
            events.append("take_deferred_mask_job")
            return orig_take(slot, pf)

        for target, name, repl in (
            (tracker_mod, "compose_player_index_mask", compose),
            (PlayerSlotState, "finalize_deferred_mask", finalize),
            (PlayerSlotState, "take_deferred_mask_job", take),
        ):
            p = mock.patch.object(target, name, repl)
            p.start()
            self.addCleanup(p.stop)

    def _hook(self, events: List[str], seen: List[tuple]):
        def on_pose_ready(players, tracked_mask):
            events.append("pose_ready")
            seen.append((
                threading.get_ident(),
                int(tracked_mask),
                [pf.body_mask is None for pf in players if pf is not None and pf.tracked],
                list(players),
            ))
        return on_pose_ready

    def test_called_synchronously_before_the_masks_are_built(self):
        events: List[str] = []
        seen: List[tuple] = []
        self._spy_masks(events)
        rows = scenario_two_player_masks(self, on_pose_ready=self._hook(events, seen))
        self.assertEqual(len(seen), len(rows))
        self.assertTrue(all(s[0] == threading.get_ident() for s in seen), "same thread as the caller")
        self.assertEqual([s[1] for s in seen], [r[0] for r in rows], "tracked_mask passed to the hook")
        self.assertTrue(all(all(s[2]) for s in seen), "no tracked player has a mask yet when the hook runs")
        self.assertTrue(any(s[2] for s in seen))
        frames = "|".join(events).split("pose_ready")[1:]
        for f in frames:
            self.assertIn("compose_index_mask", f, "the index mask is composed after the hook")
        self.assertEqual(events[0], "pose_ready", "nothing mask-related runs before the first hook")
        # Masks are built after the hook returned: the same frames now carry them
        last_players = seen[-1][3]
        self.assertTrue(all(pf.body_mask is not None for pf in last_players if pf is not None and pf.tracked))

    def test_offloaded_mask_jobs_are_taken_after_the_hook(self):
        events: List[str] = []
        seen: List[tuple] = []
        self._spy_masks(events)
        rows = scenario_two_player_masks(self, on_pose_ready=self._hook(events, seen), offload_mask=True)
        self.assertNotIn("compose_index_mask", events)
        self.assertNotIn("finalize_deferred_mask", events)
        for f in "|".join(events).split("pose_ready")[1:]:
            self.assertIn("take_deferred_mask_job", f)
        self.assertEqual(events[0], "pose_ready")
        self.assertTrue(all(r[3] is None for r in rows), "no index mask when offloaded")
        self.assertEqual([r[4] for r in rows], [bin(r[0]).count("1") for r in rows], "one mask job per tracked player")

    def test_relay_path_calls_the_hook_before_the_masks_too(self):
        events: List[str] = []
        seen: List[tuple] = []
        self._spy_masks(events)
        backend = _ScriptedBackend()
        tr = self._make(1, backend)
        rows = self._run(tr, backend, [[_Dancer(0.5)]] * 12, relay=True, on_pose_ready=self._hook(events, seen))
        self.assertEqual(len(seen), 12)
        self.assertEqual(_calls(rows), {"submit_video_relay": 12})
        for f in "|".join(events).split("pose_ready")[1:]:
            self.assertIn("compose_index_mask", f)

    def test_an_exception_in_the_hook_is_swallowed(self):
        def boom(players, tracked_mask):
            raise RuntimeError("publish failed")

        quiet = scenario_two_player_masks(self, on_pose_ready=lambda players, mask: None)
        self.clock.now = 1000.0
        loud = scenario_two_player_masks(self, on_pose_ready=boom)
        self.assertEqual(loud, quiet, "a raising hook changes nothing in the frame results")
        self.assertTrue(any(r[0] for r in loud))


class TestStereoRectifyOnce(_CharacterizationBase):
    def test_one_rectify_per_frame_with_detections(self):
        backend = _ScriptedBackend()
        tr = self._make(1, backend)
        calls: List[tuple] = []
        orig = tr.stereo_engine.calibrator.rectify

        def rectify(first, second, *a, **kw):
            calls.append((first.shape, second.shape))
            return orig(first, second, *a, **kw)

        tr.stereo_engine.calibrator.rectify = rectify
        a = _Dancer(0.50, color=_BLUE)
        rows = self._run(tr, backend, [[a]] * 20 + [[]] * 5 + [[a]] * 5, stereo=True)
        self.assertEqual([r[11] for r in rows], list(range(1, 21)) + [20] * 5 + list(range(21, 26)))
        self.assertEqual(len(calls), 25)

    def test_primary_eye_goes_first_for_the_left_geometric_eye(self):
        backend = _ScriptedBackend()
        tr = self._make(1, backend)
        order: List[str] = []
        frames: Dict[str, Any] = {}

        def rectify(first, second, *a, **kw):
            order.append("primary_first" if first is frames["primary"] else "left_first")
            return first, second

        tr.stereo_engine.calibrator.rectify = rectify
        a = _Dancer(0.50)
        for f, eye in enumerate(("right", "left")):
            self.clock.now = 1000.0 + f / FPS
            backend.people, backend.t = [a], f / FPS
            frames["primary"] = _draw_frame([a], f / FPS)
            left = np.roll(frames["primary"], -6, axis=1)
            tr.process_frame_multi(frames["primary"], frame_left=left, primary_eye=eye)
        # PS4 "right" eye = geometric left camera: rectify(primary, frame_left); "left" eye: rectify(frame_left, primary)
        self.assertEqual(order, ["primary_first", "left_first"])

    def test_a_failing_rectify_leaves_the_sequence_unchanged(self):
        backend = _ScriptedBackend()
        tr = self._make(1, backend)

        def rectify(*_a, **_kw):
            raise RuntimeError("no maps")

        tr.stereo_engine.calibrator.rectify = rectify
        rows = self._run(tr, backend, [[_Dancer(0.50)]] * 10, stereo=True)
        self.assertEqual([r[11] for r in rows], [0] * 10)
        self.assertEqual(rows[-1][0], 1, "tracking goes on without the rectified pair")


# ---------------------------------------------------------------------------
# Game admission traces (guards the _admit_for_game split)
# ---------------------------------------------------------------------------
def _adm_pose(cx, t, dancing, *, sh_w=0.10, stepping=False, n=33, wrist_vis=0.95):
    """Shoulders at `cx`; wrists swing when `dancing`; feet step with `stepping`; `n` < 29 drops the ankles."""
    lm = [_lm(cx, 0.5) for _ in range(33)]
    lm[11] = _lm(cx - sh_w / 2, 0.35)
    lm[12] = _lm(cx + sh_w / 2, 0.35)
    swing = 0.12 * math.sin(2 * math.pi * 1.5 * t) if dancing else 0.0
    lm[15] = _lm(cx - sh_w + swing, 0.30 - swing, vis=wrist_vis)
    lm[16] = _lm(cx + sh_w - swing, 0.30 + swing, vis=wrist_vis)
    step = 0.06 * math.sin(2 * math.pi * 1.0 * t) if stepping else 0.0
    lm[27] = _lm(cx - sh_w / 2 + step, 0.85 - abs(step) * 0.3)
    lm[28] = _lm(cx + sh_w / 2 + step, 0.85)
    return lm[:n]


class _AdmissionHarness:
    """A __new__-built tracker (as tests/test_game_admission.py) whose _admit_for_game is traced frame by frame."""

    def __init__(self) -> None:
        tr = SkalitzTracker.__new__(SkalitzTracker)
        tr.max_players = 4
        tr.cfg = {}
        tr._admission = [SkalitzTracker._new_admission() for _ in range(4)]
        tr.slots = [SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None) for _ in range(4)]
        self.tr = tr
        self.t = 0.0
        self.rows: List[tuple] = []

    def run(self, seconds: float, people: Dict[int, dict], stereo: bool = False) -> set:
        """people: {slot: dict(cx=f(t), dance=f(t), z=, step=f(t), unseen=f(t), n=, wrist_vis=)}."""
        in_game: set = set()
        for _ in range(int(round(seconds * FPS))):
            self.t += 1.0 / FPS
            out: List[Any] = [None] * 4
            for i, slot in enumerate(self.tr.slots):
                p = people.get(i)
                if p is None:
                    slot.is_currently_tracked, slot.last_norm_landmarks = False, None
                    continue
                if p.get("unseen", lambda t: False)(self.t):
                    slot.is_currently_tracked, slot.last_norm_landmarks = True, None
                    out[i] = PlayerFrame(slot_index=i, tracked=True, kinect_joints=[(0, 0, 0, 1)] * 25,
                                         norm_landmarks=None, center_z=p.get("z", 2.0), coasting=True)
                    continue
                lms = _adm_pose(
                    p["cx"](self.t), self.t, p["dance"](self.t), stepping=p.get("step", lambda t: False)(self.t),
                    n=p.get("n", 33), wrist_vis=p.get("wrist_vis", 0.95),
                )
                slot.is_currently_tracked, slot.last_norm_landmarks = True, lms
                out[i] = PlayerFrame(slot_index=i, tracked=True, kinect_joints=[(0, 0, 0, 1)] * 25,
                                     norm_landmarks=lms, center_z=p.get("z", 2.0))
            res = self.tr._admit_for_game(self.tr.slots, out, 1000.0 + self.t, stereo=stereo)
            in_game = {i for i, pf in enumerate(res) if pf is not None and pf.tracked}
            self.rows.append(self._row(res, in_game))
        return in_game

    def _row(self, res: List[Any], in_game: set) -> tuple:
        tr = self.tr
        adm = tuple(
            (
                bool(a["in_game"]), bool(a["held"]), _r(a["since"]), _r(a["last_active"]), _r(a["shadow_t"]),
                _r(a.get("unseen_s")), len(a["moves"]), _r(sum(s for _, s in a["moves"])),
                len(a.get("legs", ())), _r(sum(s for _, s in a.get("legs", ()))), len(a["drift"]),
                None if a["pos"] is None else tuple(_r(v) for v in a["pos"]),
            )
            for a in tr._admission
        )
        return (
            tuple(sorted(in_game)),
            tuple(None if pf is None else (pf.slot_index, bool(pf.tracked)) for pf in res),
            adm,
            tuple(tuple(_r(v) if isinstance(v, float) else v for v in g) for g in getattr(tr, "_admit_ghosts", [])),
            tuple(tuple(_r(v) if isinstance(v, float) else v for v in g[:4]) for g in getattr(tr, "_static_ghosts", [])),
            tuple(sorted(getattr(tr, "_game_slot_of", {}).items())),
        )


def _at(x):
    return lambda t: x


_ALWAYS, _NEVER = (lambda t: True), (lambda t: False)


def admission_join(h: _AdmissionHarness) -> List[set]:
    """A dancer plays at once; a second joins after dancing in place; on stereo a third too far back never joins."""
    p1 = dict(cx=_at(0.3), dance=_ALWAYS, z=2.0)
    p2 = dict(cx=_at(0.75), dance=_ALWAYS, z=2.2)
    far = dict(cx=_at(0.55), dance=_ALWAYS, z=4.0)
    return [h.run(1.0, {0: p1}, stereo=True), h.run(3.0, {0: p1, 1: p2}, stereo=True),
            h.run(3.0, {0: p1, 1: p2, 2: far}, stereo=True)]


def admission_watcher_and_still_player(h: _AdmissionHarness) -> List[set]:
    """A watcher never joins (and is remembered as a still ghost when lost); a player standing still leaves."""
    p1 = dict(cx=_at(0.3), dance=_ALWAYS)
    p1_still = dict(cx=_at(0.3), dance=_NEVER)
    p2 = dict(cx=_at(0.75), dance=_ALWAYS)
    watcher = dict(cx=_at(0.55), dance=_NEVER)
    return [
        h.run(1.0, {0: p1, 2: watcher}),
        h.run(3.0, {0: p1, 1: p2, 2: watcher}),
        h.run(17.0, {0: p1_still, 1: p2, 2: watcher}),
        h.run(1.0, {0: p1_still, 1: p2}),
        h.run(3.0, {0: p1, 1: p2}),
    ]


def admission_handover(h: _AdmissionHarness) -> List[set]:
    """Second pose sitting on the player takes over when they are lost; then a lost player found in another slot."""
    p1 = dict(cx=_at(0.3), dance=_ALWAYS)
    dup = dict(cx=_at(0.32), dance=_ALWAYS)
    moved = dict(cx=_at(0.33), dance=_NEVER)
    return [
        h.run(2.0, {0: p1}),
        h.run(0.5, {0: p1, 1: dup}),
        h.run(0.2, {1: dup}),
        h.run(0.3, {}),
        h.run(0.5, {3: moved}),
        h.run(1.0, {3: moved, 2: dict(cx=_at(0.8), dance=_ALWAYS)}),
    ]


def admission_no_ankles_and_low_wrists(h: _AdmissionHarness) -> List[set]:
    """
    Players stepping with their arms down while another dances: with ankles (33 landmarks) they stay in, without
    (27 landmarks) they leave; a dancer whose wrists are barely seen, or who coasts half the time, is traced too.
    """
    p1 = dict(cx=_at(0.2), dance=_ALWAYS)
    p2 = dict(cx=_at(0.45), dance=_ALWAYS)
    p3 = dict(cx=_at(0.7), dance=_ALWAYS)
    p1_steps = dict(cx=_at(0.2), dance=_NEVER, step=_ALWAYS, n=27)
    p3_steps = dict(cx=_at(0.7), dance=_NEVER, step=_ALWAYS)
    dim = dict(cx=_at(0.9), dance=_ALWAYS, wrist_vis=0.3)
    flicker = dict(cx=_at(0.9), dance=_ALWAYS, unseen=lambda t: int(t * 10) % 2 == 0)
    return [
        h.run(4.0, {0: p1, 1: p2, 2: p3}),
        h.run(17.0, {0: p1_steps, 1: p2, 2: p3_steps, 3: dim}),
        h.run(4.0, {0: p1_steps, 1: p2, 2: p3_steps, 3: flicker}),
    ]


_ADMISSION_GOLDEN = {
    "join": "82fb49366a19ecdf80b7f843ffd864c8f73de617893e435ddf7489f94670318b",
    "watcher_and_still_player": "822fe6f500d72ce682819f34ea8e373d44ec979edb0c00cda566922a729666bf",
    "handover": "bb21277fd66054400c98920336d9dc143ec5cf97cf2c9ce45810c4e5124a22f9",
    "no_ankles_and_low_wrists": "34a152dfa7ecbb9d685b0d09de88d7ab86418052348e04c639c072feaa96c8d2",
}


class TestAdmissionGoldenTraces(unittest.TestCase):
    def _check(self, name: str, scenario, expected_sets: List[set]) -> None:
        h = _AdmissionHarness()
        sets = scenario(h)
        h2 = _AdmissionHarness()
        scenario(h2)
        self.assertEqual(h.rows, h2.rows, "the same script gives the same trace")
        got = _digest(h.rows)
        if _PRINT_GOLDEN:
            print(f"\nGOLDEN admission {name}: {got} {sets}")
        self.assertEqual(sets, expected_sets)
        self.assertEqual(got, _ADMISSION_GOLDEN[name], f"admission trace '{name}' changed")

    def test_join(self):
        self._check("join", admission_join, [{0}, {0, 1}, {0, 1}])

    def test_watcher_and_still_player(self):
        self._check("watcher_and_still_player", admission_watcher_and_still_player, [{0}, {0, 1}, {0, 1}, {1}, {0, 1}])

    def test_handover(self):
        self._check("handover", admission_handover, [{0}, {0}, {1}, set(), {3}, {3}])

    def test_no_ankles_and_low_wrists(self):
        self._check("no_ankles_and_low_wrists", admission_no_ankles_and_low_wrists, [{0, 1, 2}, {0, 1, 2}, {1, 2, 3}])


# ---------------------------------------------------------------------------
# Host contract of the tracker mixins
# ---------------------------------------------------------------------------
_MIXINS = (
    (TrackerCropSchedulerMixin, "_CROP_HOST_METHODS"),
    (TrackerGameSlotsMixin, "_GAME_SLOTS_HOST_METHODS"),
    (TrackerProbeAndIdleMixin, "_PROBE_HOST_METHODS"),
)


class TestTrackerMixinContracts(unittest.TestCase):
    """Each mixin's annotations name host state and owned state; SkalitzTracker.__init__ must set all of it."""

    def setUp(self) -> None:
        self.tr = SkalitzTracker(max_players=4, backend=_ScriptedBackend(), cfg=_default_cfg(max_players=4))
        self.addCleanup(self.tr.close)

    @staticmethod
    def _declared(mixin) -> set:
        return set(inspect.get_annotations(mixin))

    def test_every_annotated_name_is_set_by_init(self):
        state = vars(self.tr)
        for mixin, _ in _MIXINS:
            names = self._declared(mixin)
            self.assertTrue(names, f"{mixin.__name__} declares its contract")
            lazy = set(vars(mixin).get("_CROP_LAZY_STATE", ()))
            self.assertFalse(names & lazy, "lazy state is not annotated")
            missing = sorted(n for n in names if n not in state)
            self.assertEqual(missing, [], f"{mixin.__name__}: not set by SkalitzTracker.__init__")

    def test_lazy_state_stays_lazy(self):
        for name in TrackerCropSchedulerMixin._CROP_LAZY_STATE:
            self.assertNotIn(name, vars(self.tr), f"{name} is created on first use")
            self.assertFalse(hasattr(SkalitzTracker, name), f"{name} has no class-level default")

    def test_annotations_create_no_class_attributes(self):
        # The __new__-built trackers in tests/ rely on getattr defaults; a class attribute would shadow them
        for mixin, _ in _MIXINS:
            for name in self._declared(mixin):
                self.assertNotIn(name, vars(mixin), f"{mixin.__name__}.{name} must stay annotation-only")
                self.assertFalse(hasattr(SkalitzTracker, name), f"SkalitzTracker.{name} has a class value")

    def test_host_methods_and_constants_exist(self):
        for mixin, attr in _MIXINS:
            for name in vars(mixin)[attr]:
                self.assertTrue(callable(getattr(SkalitzTracker, name, None)), f"{mixin.__name__} needs {name}")
                self.assertNotIn(name, vars(mixin), f"{name} is a host method, not {mixin.__name__}'s own")
        for name in TrackerCropSchedulerMixin._CROP_HOST_CONSTANTS:
            self.assertTrue(hasattr(SkalitzTracker, name), name)

    def test_annotated_names_are_used_by_the_mixin(self):
        # A declared name that the mixin's code no longer mentions is a stale contract line
        for mixin, _ in _MIXINS:
            src = inspect.getsource(sys.modules[mixin.__module__])
            for name in self._declared(mixin):
                self.assertGreaterEqual(src.count(name), 2, f"{mixin.__name__}.{name} is declared but unused")


if __name__ == "__main__":
    unittest.main()
