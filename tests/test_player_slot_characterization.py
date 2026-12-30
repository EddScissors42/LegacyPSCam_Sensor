"""
Characterization (golden) tests of `PlayerSlotState.process_detection` and the player silhouette masks.

They pin what one slot outputs, frame by frame, for deterministic synthetic dancers under the DEFAULT
filter chain (unified estimator on, no limb angle filter): the PlayerFrame (Kinect joints, body25, pixels,
hand details, mask), the per-slot state the next frame depends on, and every call a fake stereo engine sees.
The golden data lives in tests/fixtures/player_slot_golden.json and was recorded from the code as it was
before the process_detection decomposition, so a behavior-preserving refactor must reproduce it.

The fixture keeps the records with floats rounded to 7 decimals (the heavy joint lists only on every other
frame) and compares them to 1e-6, because numpy/OpenCV SIMD kernels and libm may differ in the last bits on
another CPU; masks compare by pixel count. It also keeps a sha1 of the full-precision records of each scenario:
LEGACYPSCAM_GOLDEN_STRICT=1 checks that instead (bit for bit, mask bytes included), which holds on the machine
the fixture was recorded on.

Regenerate ONLY for an intended behavior change:
    LEGACYPSCAM_REGEN_GOLDEN=1 python -m unittest tests.test_player_slot_characterization
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import random
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skalitz.engine.player_slot import PlayerSlotState  # noqa: E402
from skalitz.vision.body_mask import build_body_mask, extract_joints_2d  # noqa: E402

GOLDEN_PATH = Path(__file__).resolve().parent / "fixtures" / "player_slot_golden.json"
REGEN = os.environ.get("LEGACYPSCAM_REGEN_GOLDEN", "") == "1"
STRICT = os.environ.get("LEGACYPSCAM_GOLDEN_STRICT", "") == "1"

W, H = 640, 480
FRAME = np.full((H, W, 3), 90, np.uint8)
FRAME[120:360, 260:380] = (40, 120, 200)  # a "shirt" so the colour gates have something to look at
FRAME_LEFT = np.full((H, W), 80, np.uint8)
BASE_CFG = {"camera_mode": "webcam", "baseline_z_m": 2.2, "depth_gain": 0.78, "hip_height_m": 1.0}

# MediaPipe world landmarks (metres, hips at the origin, y down) of a standing dancer
_BASE = {
    0: (0.0, -0.62, -0.10), 7: (0.07, -0.62, 0.0), 8: (-0.07, -0.62, 0.0), 11: (0.18, -0.48, 0.0),
    12: (-0.18, -0.48, 0.0), 13: (0.24, -0.22, 0.0), 14: (-0.24, -0.22, 0.0), 15: (0.30, 0.02, -0.02),
    16: (-0.30, 0.02, -0.02), 23: (0.10, 0.0, 0.0), 24: (-0.10, 0.0, 0.0), 25: (0.11, 0.42, 0.0),
    26: (-0.11, 0.42, 0.0), 27: (0.11, 0.82, 0.0), 28: (-0.11, 0.82, 0.0), 29: (0.11, 0.86, 0.03),
    30: (-0.11, 0.86, 0.03), 31: (0.13, 0.88, -0.12), 32: (-0.13, 0.88, -0.12),
}
for _dst in (1, 2, 3, 4, 5, 6, 9, 10):
    _BASE[_dst] = _BASE[0]


class _Lm:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x, y, z, vis=0.95, pres=0.95):
        self.x, self.y, self.z, self.visibility, self.presence = float(x), float(y), float(z), float(vis), float(pres)


def dancer(t: float, *, cx: float = 0.5, hip_y: float = 0.55, per_m: float = 0.40, arm_up: float = 0.0,
           vis: Optional[Dict[int, float]] = None, jitter: Optional[random.Random] = None):
    """(world, norm) landmarks at time `t`: left arm swings, right arm waves, legs step a little."""
    a = math.sin(2.0 * math.pi * 1.1 * t)
    b = math.sin(2.0 * math.pi * 0.7 * t + 0.6)
    pts = dict(_BASE)
    pts[13] = (0.30, -0.30 - 0.10 * a - arm_up * 0.25, -0.05 - 0.04 * b)
    pts[15] = (0.42, -0.30 - 0.30 * a - arm_up * 0.55, -0.10 - 0.06 * b)
    pts[14] = (-0.26, -0.26 + 0.06 * b, 0.02)
    pts[16] = (-0.34 - 0.05 * b, -0.02 + 0.20 * b, -0.04)
    pts[25] = (0.11 + 0.04 * b, 0.42, -0.05 * b)
    pts[27] = (0.11 + 0.06 * b, 0.82, -0.02 * b)
    pts[31] = (0.13 + 0.06 * b, 0.88, -0.12)
    for elbow, wrist, ids in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
        e, w = np.array(pts[elbow], float), np.array(pts[wrist], float)
        d = (w - e) / max(1e-6, float(np.linalg.norm(w - e)))
        pts[ids[0]] = tuple(w + d * 0.08 + np.array([0.0, 0.0, 0.01]))
        pts[ids[1]] = tuple(w + d * 0.09)
        pts[ids[2]] = tuple(w + d * 0.05 + np.array([0.0, -0.02, 0.0]))
    vis = vis or {}
    world, norm = [], []
    for i in range(33):
        x, y, z = pts[i]
        if jitter is not None:
            x += (jitter.random() - 0.5) * 0.01
            y += (jitter.random() - 0.5) * 0.01
        v = vis.get(i, 0.95)
        world.append(_Lm(x, y, z, v, v))
        norm.append(_Lm(cx + x * per_m * 0.75, hip_y + y * per_m, z, v, v))
    return world, norm


class _Clock:
    """Stands in for time.perf_counter: 0.5 ms per call, plus one frame per `advance`."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        self.t += 0.0005
        return self.t

    def advance(self, dt: float = 1.0 / 30.0) -> None:
        self.t += dt


class _Seg:
    def __init__(self, arr) -> None:
        self._arr = arr

    def numpy_view(self):
        return self._arr


class _BadSeg:
    def numpy_view(self):
        raise RuntimeError("tensor gone")


def seg_for(norm_lms, shape=(240, 320), ndim3=False, cut_top=0, erase=None):
    """A soft probability map of the dancers' anatomical silhouettes (what MediaPipe's tensor looks like)."""
    hh, ww = shape
    acc = np.zeros((hh, ww), np.float32)
    for lm in norm_lms:
        m = build_body_mask(lm, ww, hh)
        if m is not None:
            acc = np.maximum(acc, m.astype(np.float32) / 255.0)
    acc = cv2.GaussianBlur(acc, (5, 5), 0)
    if cut_top:
        acc[:cut_top, :] = 0.0
    if erase is not None:
        x0, y0, x1, y1 = erase
        acc[y0:y1, x0:x1] = 0.0
    return acc[:, :, None] if ndim3 else acc


class _FakeStereo:
    """Records every call the slot makes; returns fixed depths. `fail` = set of stages that raise."""

    _supports_slot_index = True
    _supports_skip_non_arm_lk = True
    baseline_m = 0.08

    def __init__(self, log: List[Any], fail=(), bg_every: int = 1) -> None:
        self.log = log
        self.fail = set(fail)
        self.bg_every = bg_every
        self._bg_calls = 0
        outer = self

        class _Cal:
            fx = 520.0

            def rectify(self, a, b):
                outer.log.append(["rectify", outer.tag(a), outer.tag(b)])
                return a, b

        self.calibrator = _Cal()
        self.rect_pair = None

    def tag(self, arr) -> str:
        if self.rect_pair is not None:
            if arr is self.rect_pair[0]:
                return "RL"
            if arr is self.rect_pair[1]:
                return "RR"
        if arr is FRAME_LEFT:
            return "LEFT"
        if arr is FRAME:
            return "BGR"
        if isinstance(arr, np.ndarray) and np.shares_memory(arr, FRAME):
            return "BGR_G"
        return "?"

    def triangulate_sparse_joints(self, rl, rr, joints, primary_eye="right", **kw):
        ids = sorted(joints)
        self.log.append(["tri", self.tag(rl), self.tag(rr), ids, primary_eye, sorted(kw.items())])
        if ids == [6, 10] and "wrists" in self.fail:
            raise RuntimeError("wrist tri failed")
        if ids != [6, 10] and "full" in self.fail:
            raise RuntimeError("full tri failed")
        return {j: (0.01 * j - 0.1, -0.5 + 0.02 * j, 2.2 + 0.01 * (j % 3), 0.9) for j in ids}

    def rescue_occluded_arm_depth(self, rl, rr, joints, existing, parent_z_m, primary_eye="right", **kw):
        self.log.append(["rescue", sorted(joints), sorted(existing), round(float(parent_z_m), 9), primary_eye,
                         sorted(kw.items())])
        return {5: (0.25, -0.2, 2.05, 0.7), 6: (0.35, -0.1, 1.95, 0.7)}

    def compute_confirmed_background_mask_cached(self, rl, rr, **kw):
        self._bg_calls += 1
        rec = {k: (round(float(v), 9) if isinstance(v, float) else v) for k, v in kw.items()}
        self.log.append(["bg", self.tag(rl), self.tag(rr), sorted(rec.items())])
        if "bg" in self.fail:
            raise RuntimeError("sgbm failed")
        if self._bg_calls % self.bg_every:
            return None
        m = np.zeros((240, 320), np.uint8)
        m[:, :40] = 255
        m[:30, :] = 255
        return m


# ---------------------------------------------------------------------------------------------- recording

def _f(v: Any) -> Any:
    """JSON-safe canonical form (tuples -> lists, numpy scalars -> python)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, dict):
        return {str(k): _f(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, np.ndarray):
        return _mask(v)
    if isinstance(v, (list, tuple)):
        return [_f(x) for x in v]
    return repr(v)


def _mask(m: Optional[np.ndarray]) -> Any:
    if m is None:
        return None
    m = np.ascontiguousarray(m)
    return {"mask_sha1": hashlib.sha1(m.tobytes()).hexdigest(), "nnz": int(np.count_nonzero(m)),
            "shape": list(m.shape), "dtype": str(m.dtype)}


def _ident(obj: Any, refs: Dict[str, Any]) -> Any:
    if obj is None:
        return None
    for name, ref in refs.items():
        if ref is not None and obj is ref:
            return name
    if isinstance(obj, list) and obj and hasattr(obj[0], "x"):
        return {"new_lms": [[float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0))] for lm in obj]}
    return repr(type(obj))


def _frame_rec(pf: Any, refs: Dict[str, Any]) -> Any:
    if pf is None:
        return None
    b = pf.body25
    return {
        "tracked": pf.tracked,
        "coasting": pf.coasting,
        "kinect_joints": "=body25.joints" if (b is not None and pf.kinect_joints is b.get("joints"))
        else _f(pf.kinect_joints),
        "body25": None if b is None else _f({k: b[k] for k in sorted(b)}),
        "pixel_joints": _f(pf.pixel_joints),
        "pixel_hand_details": _f(pf.pixel_hand_details),
        "body_mask": _mask(pf.body_mask),
        "norm_landmarks": _ident(pf.norm_landmarks, refs),
        "calibration_tier": pf.calibration_tier,
        "is_calibrated": pf.is_calibrated,
        "center_z": _f(pf.center_z),
    }


def _deferred_rec(args: Any, refs: Dict[str, Any]) -> Any:
    if args is None:
        return None
    seg, nlm, mw, mh, fn, other, crowded, bg, mode = args
    return {
        "len": len(args),
        "seg": None if seg is None else ("refs:" + str(_ident(seg, refs))),
        "norm_lm": _ident(nlm, refs),
        "mw": mw,
        "mh": mh,
        "fn": getattr(fn, "__name__", repr(fn)),
        "other": _ident(other, refs) if not isinstance(other, list) or not other or hasattr(other[0], "x")
        else ["list", [_ident(o, refs) for o in other]],
        "crowded": crowded,
        "bg": _mask(bg),
        "mode": mode,
    }


def _slot_rec(slot: PlayerSlotState, refs: Dict[str, Any]) -> Any:
    cal = slot.calibrator
    return {
        "leg_offsets": _f(slot._last_leg_offsets),
        "stereo_tick": slot._stereo_tick,
        "cached_bg": _mask(slot._cached_stereo_bg_mask),
        "entry_streak": slot._entry_confirm_streak,
        "entry_anchor": _f(slot._entry_prev_anchor),
        "dt_det": _f(slot._dt_since_detection),
        "dt_adv": _f(slot._dt_since_advance),
        "last_norm": _ident(slot.last_norm_landmarks, refs),
        "stereo_fb": _f(getattr(cal, "stereo_fb", None)),
        "stereo_baseline_z": _f(cal.stereo_baseline_z),
        "scale": _f(cal.scale),
        "warned_stereo": slot._warned_stereo_err,
        "warned_seg": slot._warned_seg_err,
        "own_latency": _f(slot._own_latency_ms),
        "pose_interval": _f(slot._pose_interval_ms),
        "prediction_sec": _f(getattr(slot.smoother, "last_prediction_sec", None)),
        "seg_ema_shape": None if slot._seg_prob_ema is None else list(slot._seg_prob_ema.shape),
        "deferred": _deferred_rec(slot._deferred_mask_args, refs),
    }


def _call(slot, world, norm, positional=False, **kw):
    base = dict(
        seg_mask_obj=None, frame_bgr=FRAME, frame_left=None, stereo_engine=None, stereo_mode="disabled",
        extract_joints_2d_fn=extract_joints_2d, build_body_mask_fn=build_body_mask, dt_infer=1.0 / 30.0,
        w=W, h=H, segmentation_mode="geometric",
    )
    base.update(kw)
    if positional:
        gate = base.pop("enforce_single_person_gate", False)
        order = ("seg_mask_obj", "frame_bgr", "frame_left", "stereo_engine", "stereo_mode", "extract_joints_2d_fn",
                 "build_body_mask_fn", "dt_infer", "w", "h")
        pos = [base.pop(k) for k in order]
        return slot.process_detection(world, norm, *pos, gate, **base)
    return slot.process_detection(world_lm=world, norm_lm=norm, **base)


def _run(steps, cfg=None, slot_index=0, stereo=None, prepare=None) -> List[Any]:
    """`steps`: list of (kind, payload). kind 'det' -> (world, norm, kwargs); 'miss' -> handle_missing kwargs."""
    clock = _Clock()
    out: List[Any] = []
    buf = io.StringIO()
    with mock.patch("time.perf_counter", clock), contextlib.redirect_stdout(buf):
        slot = PlayerSlotState(slot_index, 0.75, 1.75, dict(BASE_CFG, **(cfg or {})))
        if prepare is not None:
            prepare(slot)
        for i, (kind, payload) in enumerate(steps):
            clock.advance()
            if kind == "det":
                world, norm, kw = payload
                kw = dict(kw)
                hook = kw.pop("_hook", None)
                if hook is not None:
                    hook(slot)
                refs = {"input": norm, "other": kw.get("other_norm_lm"), "others": kw.get("other_norm_lms"),
                        "seg": kw.get("seg_mask_obj")}
                if stereo is not None:
                    kw.setdefault("frame_left", FRAME_LEFT)
                    kw.setdefault("stereo_engine", stereo)
                    kw.setdefault("stereo_mode", "sparse_metric")
                    stereo.rect_pair = kw.get("rectified_stereo")
                pf = _call(slot, world, norm, **kw)
            else:
                refs = {}
                pf = slot.handle_missing(**payload)
            rec = {"i": i, "kind": kind, "frame": _frame_rec(pf, refs), "slot": _slot_rec(slot, refs)}
            if stereo is not None:
                rec["stereo_calls"] = _f(stereo.log)
                stereo.log.clear()
            out.append(rec)
    out.append({"stdout": buf.getvalue()})
    return out


def _dets(n, start=0, **kw):
    hooks = kw.pop("_per_frame", None)
    steps = []
    for i in range(start, start + n):
        dkw = dict(kw)
        if hooks is not None:
            dkw.update(hooks(i))
        lm_kw = {k: dkw.pop(k) for k in list(dkw) if k in ("cx", "hip_y", "per_m", "arm_up", "vis")}
        world, norm = dancer(i / 30.0, **lm_kw)
        steps.append(("det", (world, norm, dkw)))
    return steps


# ---------------------------------------------------------------------------------------------- scenarios

def scen_mono_full_body():
    return _run(_dets(40))


def scen_mono_positional():
    return _run(_dets(40, positional=True))


def scen_legs_and_hips_occluded():
    def per(i):
        if i < 15:
            return {}
        if i < 25:   # hips hidden, left leg seen, right leg knee-only
            return {"vis": {23: 0.1, 24: 0.1, 28: 0.08, 30: 0.08, 32: 0.08, 26: 0.5}}
        return {"vis": {23: 0.1, 24: 0.1, 25: 0.1, 26: 0.1, 27: 0.08, 28: 0.08, 29: 0.08, 30: 0.08, 31: 0.08,
                        32: 0.08}}
    return _run(_dets(36, _per_frame=per))


def scen_small_space_arm_off_top():
    def per(i):
        kw = {"per_m": 0.80, "hip_y": 0.80, "arm_up": min(1.0, i / 15.0)}
        if i % 4 == 3:
            kw["defer_mask"] = True
        return kw
    return _run(_dets(30, _per_frame=per), cfg={"small_space_assist_enabled": True})


def scen_entry_gate():
    def per(i):
        kw = {"enforce_single_person_gate": True}
        if i < 6:
            kw["cx"] = 0.25 if i % 2 else 0.75   # jumpy hallucination: never confirms
        if i == 14:
            kw["bypass_entry_confirm"] = True
        if i in (18, 19):
            kw["_hook"] = lambda s: setattr(s.person_lock, "validate_candidate", lambda *a, **k: False)
        if i == 20:
            kw["_hook"] = lambda s: s.person_lock.__dict__.pop("validate_candidate", None)
        return kw
    return _run(_dets(26, _per_frame=per), cfg={"entry_confirm_frames": 4})


def _stereo_scenario(primary_eye, rectified, multi, fail=(), n=16, slot_index=0, cfg=None):
    log: List[Any] = []
    eng = _FakeStereo(log, fail=fail, bg_every=2)
    rect = (np.full((H, W), 70, np.uint8), np.full((H, W), 75, np.uint8)) if rectified else None
    loads = [20.0, 20.0, 20.0, 27.5, 27.5, 27.5, 31.5, 31.5, 20.0, None, 27.5, 20.0, 20.0, 31.5, 20.0, 20.0]

    def per(i):
        kw = {"primary_eye": primary_eye, "multi_player_mode": multi, "infer_ms_ema": loads[i % len(loads)],
              "stereo_frame_token": 100 + i}
        if rect is not None:
            kw["rectified_stereo"] = rect
        if i in (4, 5, 11):
            kw["vis"] = {13: 0.40}   # left elbow half hidden: arm rescue
        return kw
    return _run(_dets(n, _per_frame=per), cfg=dict({"camera_mode": "pscam"}, **(cfg or {})), stereo=eng,
                slot_index=slot_index)


def scen_stereo_right_unrectified():
    return _stereo_scenario("right", False, False)


def scen_stereo_left_rectified_multi():
    return _stereo_scenario("left", True, True, slot_index=1)


def scen_stereo_full_path_raises():
    return _stereo_scenario("right", False, True, fail=("full",))


def scen_stereo_wrist_path_raises():
    return _stereo_scenario("left", False, True, fail=("wrists",))


def scen_stereo_depth_gate_raises_and_disabled():
    a = _stereo_scenario("right", False, False, fail=("bg",), n=8)
    b = _stereo_scenario("right", False, False, n=8, cfg={"stereo_depth_gate_enabled": False})
    return a + b


def scen_masks_through_slot():
    """accurate / fast neural masks (built now or deferred), crowded with a neighbour, other_norm_lms override."""
    def per(i):
        _, me = dancer(i / 30.0)
        _, other = dancer(i / 30.0 + 0.3, cx=0.68)
        kw: Dict[str, Any] = {"seg_mask_obj": _Seg(seg_for([me, other], shape=(256, 256), ndim3=bool(i % 2)))}
        kw["segmentation_mode"] = ("accurate", "fast", "accurate", "fast", "geometric")[i % 5]
        if i >= 6:
            kw["is_crowded"] = True
            kw["other_norm_lm"] = other
        if i >= 12:
            kw["other_norm_lms"] = [] if i % 3 == 0 else [other]
        if i % 4 == 1:
            kw["defer_mask"] = True
        return kw
    return _run(_dets(20, _per_frame=per))


def scen_latency_and_phase_lead():
    out = []
    for cfg in ({}, {"adaptive_phase_lead_enabled": False}, {"kinect_target_latency_ms": 30.0},
                {"kinect_target_latency_ms": "12"}):
        out += _run(_dets(14, pipeline_latency_ms=25.0), cfg=cfg)
    return out


def scen_energy_and_root_sway():
    out = []
    for cfg in ({"energy_scale": 0.6, "energy_z_scale": 0.5, "energy_deadzone_deg": 3.0},
                {"energy_scale": "abc", "energy_z_scale": None, "energy_deadzone_deg": "x"},
                {"root_sway_filter_enabled": False}):
        out += _run(_dets(20), cfg=cfg)
    return out


def scen_optical_unswap():
    def prepare(slot):
        real = slot.wrist_flow.refine

        def refine(*a, **k):
            res = real(*a, **k)
            slot.wrist_flow.last_optical_unswapped = True
            return res
        slot.wrist_flow.refine = refine
    return _run(_dets(12), prepare=prepare)


def scen_flow_and_variable_dt():
    def per(i):
        return {"dt_infer": (None, 1 / 60, 0.08, 1 / 30)[i % 4], "sample_bgr": FRAME[::2, ::2] if i % 3 == 0 else None}
    return _run(_dets(16, _per_frame=per), cfg={"arm_optical_flow_enabled": False})


def scen_coasting_gap():
    steps = _dets(18)
    steps += [("miss", {"dt": 1.0 / 30.0, "frame_w": W, "frame_h": H})] * 3
    steps += [("miss", {"dt": 1.0 / 30.0, "frame_w": W, "frame_h": H, "is_staggered_hold": True})] * 2
    steps += _dets(8, start=23)
    steps += [("miss", {"dt": 1.0 / 30.0, "frame_w": W, "frame_h": H, "is_crowded": True})] * 2
    steps += [("miss", {"dt": 1.0 / 30.0, "frame_w": W, "frame_h": H, "is_two_player": True})] * 2
    steps += _dets(6, start=35)
    steps += [("miss", {"dt": 0.25, "frame_w": W, "frame_h": H})] * 4
    steps += _dets(6, start=45)
    return _run(steps)


def scen_mask_sequence():
    """One slot's _build_player_mask over a sequence that pins the EMA carry-over and the shape resets."""
    clock = _Clock()
    out: List[Any] = []
    buf = io.StringIO()
    with mock.patch("time.perf_counter", clock), contextlib.redirect_stdout(buf):
        slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG))
        _, me = dancer(0.2)
        _, other = dancer(0.5, cx=0.66)
        _, other2 = dancer(0.9, cx=0.30)
        sh = (me[11].x, me[11].y)
        seq = [
            ("fast", dict(seg_mask_obj=_Seg(seg_for([me], shape=(256, 256))))),
            ("fast", dict(seg_mask_obj=_Seg(seg_for([me], shape=(480, 640))))),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me])))),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me], shape=(256, 256), ndim3=True)))),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me, other])), is_crowded=True, other_norm_lm=[other, other2])),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me, other])), is_crowded=True, other_norm_lm=other)),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me, other])), is_crowded=False, other_norm_lm=other)),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me])), stereo_bg_mask=_bg_block())),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me])), stereo_bg_mask=_bg_block()[::2, ::2].copy())),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me], cut_top=int(me[0].y * 240) + 6)))),
            ("accurate", dict(seg_mask_obj=_Seg(seg_for([me], erase=(int(sh[0] * 320) + 4, 0, 320, 240))))),
            ("geometric", dict(seg_mask_obj=_Seg(seg_for([me])))),
            ("fast", dict(seg_mask_obj=_Seg(seg_for([me, other])), is_crowded=True, other_norm_lm=[other])),
            ("fast", dict(seg_mask_obj=_Seg(seg_for([me, other])), is_crowded=True, other_norm_lm=[other2])),
            ("accurate", dict(seg_mask_obj=_Seg(np.zeros((240, 320), np.float32)))),
            ("fast", dict(seg_mask_obj=_Seg(np.zeros((240, 320), np.float32)))),
            ("accurate", dict(seg_mask_obj=None)),
            ("fast", dict(seg_mask_obj=None)),
            ("accurate", dict(seg_mask_obj=_BadSeg())),
            ("fast", dict(seg_mask_obj=_BadSeg())),
            ("ACCURATE ", dict(seg_mask_obj=_Seg(seg_for([me])))),
            ("", dict(seg_mask_obj=_Seg(seg_for([me])))),
        ]
        for mode, kw in seq:
            m = slot._build_player_mask(norm_lm=me, mw=320, mh=240, build_body_mask_fn=build_body_mask,
                                        segmentation_mode=mode, **kw)
            ema = slot._seg_prob_ema
            out.append({"mode": mode, "mask": _mask(m), "warned": slot._warned_seg_err,
                        "ema_shape": None if ema is None else list(ema.shape),
                        "ema_sum": None if ema is None else float(np.sum(ema, dtype=np.float64))})
        out.append({"unpack": [len(slot._unpack_other_lms(x)) for x in (None, [], other, [other, None, other2],
                                                                        (other,), [None])]})
    out.append({"stdout": buf.getvalue()})
    return out


def _bg_block():
    m = np.zeros((240, 320), np.uint8)
    m[:, :70] = 255
    m[200:, :] = 255
    return m


SCENARIOS = {
    "mono_full_body": scen_mono_full_body,
    "legs_and_hips_occluded": scen_legs_and_hips_occluded,
    "small_space_arm_off_top": scen_small_space_arm_off_top,
    "entry_gate": scen_entry_gate,
    "stereo_right_unrectified": scen_stereo_right_unrectified,
    "stereo_left_rectified_multi": scen_stereo_left_rectified_multi,
    "stereo_full_path_raises": scen_stereo_full_path_raises,
    "stereo_wrist_path_raises": scen_stereo_wrist_path_raises,
    "stereo_depth_gate_raises_and_disabled": scen_stereo_depth_gate_raises_and_disabled,
    "masks_through_slot": scen_masks_through_slot,
    "latency_and_phase_lead": scen_latency_and_phase_lead,
    "energy_and_root_sway": scen_energy_and_root_sway,
    "optical_unswap": scen_optical_unswap,
    "flow_off_and_variable_dt": scen_flow_and_variable_dt,
    "coasting_gap": scen_coasting_gap,
    "mask_sequence": scen_mask_sequence,
}


# ---------------------------------------------------------------------------------------------- comparison

_HEAVY = ("body25", "kinect_joints", "pixel_joints", "pixel_hand_details")


def _round(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isnan(o) else round(o, 7)
    if isinstance(o, list):
        return [_round(x) for x in o]
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    return o


def _compact(records: List[Any]) -> List[Any]:
    """What the fixture stores: rounded floats, the joint lists of every other frame (and the last 4)."""
    out = []
    n = len(records)
    for k, rec in enumerate(records):
        rec = _round(rec)
        frame = rec.get("frame") if isinstance(rec, dict) else None
        if frame and rec.get("i", 0) % 2 == 1 and k < n - 5:
            rec["frame"] = {key: v for key, v in frame.items() if key not in _HEAVY}
        out.append(rec)
    return out


def _strict_digest(records: List[Any]) -> str:
    return hashlib.sha1(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()


def _diff(a: Any, b: Any, path: str = "") -> Optional[str]:
    """First difference between golden `a` and actual `b` (None when they match)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if "mask_sha1" in a and "mask_sha1" in b:
            tol = 20 + 0.01 * a["nnz"]
            if a["shape"] != b["shape"] or a["dtype"] != b["dtype"] or abs(a["nnz"] - b["nnz"]) > tol:
                return f"{path}: mask {a} != {b}"
            return None
        if sorted(a) != sorted(b):
            return f"{path}: keys {sorted(a)} != {sorted(b)}"
        for k in a:
            d = _diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = _diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool) and (isinstance(a, float) or isinstance(b, float)):
        if math.isnan(a) and math.isnan(b):
            return None
        if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6):
            return None
        return f"{path}: {a!r} != {b!r}"
    if type(a) is not type(b) or a != b:
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return None
        return f"{path}: {a!r} != {b!r}"
    return None


def _load_golden() -> Dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _actual(name: str) -> List[Any]:
    return json.loads(json.dumps(SCENARIOS[name]()))


def _regen() -> None:
    data: Dict[str, Any] = {"_strict_sha1": {}}
    for name in SCENARIOS:
        recs = _actual(name)
        data["_strict_sha1"][name] = _strict_digest(recs)
        data[name] = _compact(recs)
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_bytes(json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8"))


class TestPlayerSlotGolden(unittest.TestCase):
    """Each scenario must reproduce the recorded per-frame outputs and slot state."""

    @classmethod
    def setUpClass(cls) -> None:
        if REGEN:
            _regen()
        cls.golden = _load_golden()

    def _check(self, name: str) -> None:
        actual = _actual(name)
        self.assertIn(name, self.golden, "scenario missing from the fixture: regenerate it")
        if STRICT:
            self.assertEqual(_strict_digest(actual), self.golden["_strict_sha1"][name], f"{name}: not bit-exact")
        d = _diff(self.golden[name], _compact(actual), name)
        self.assertIsNone(d, d)

    def test_every_scenario_is_in_the_fixture(self):
        self.assertEqual(sorted(k for k in self.golden if not k.startswith("_")), sorted(SCENARIOS))
        self.assertEqual(sorted(self.golden["_strict_sha1"]), sorted(SCENARIOS))

    def test_mono_full_body(self):
        self._check("mono_full_body")

    def test_legs_and_hips_occluded(self):
        self._check("legs_and_hips_occluded")

    def test_small_space_arm_off_top(self):
        self._check("small_space_arm_off_top")

    def test_entry_gate(self):
        self._check("entry_gate")

    def test_stereo_right_unrectified(self):
        self._check("stereo_right_unrectified")

    def test_stereo_left_rectified_multi(self):
        self._check("stereo_left_rectified_multi")

    def test_stereo_full_path_raises(self):
        self._check("stereo_full_path_raises")

    def test_stereo_wrist_path_raises(self):
        self._check("stereo_wrist_path_raises")

    def test_stereo_depth_gate_raises_and_disabled(self):
        self._check("stereo_depth_gate_raises_and_disabled")

    def test_masks_through_slot(self):
        self._check("masks_through_slot")

    def test_latency_and_phase_lead(self):
        self._check("latency_and_phase_lead")

    def test_energy_and_root_sway(self):
        self._check("energy_and_root_sway")

    def test_optical_unswap(self):
        self._check("optical_unswap")

    def test_flow_off_and_variable_dt(self):
        self._check("flow_off_and_variable_dt")

    def test_coasting_gap(self):
        self._check("coasting_gap")

    def test_mask_sequence(self):
        self._check("mask_sequence")


class TestPlayerSlotContracts(unittest.TestCase):
    """Properties the golden data relies on, checked directly (no fixture)."""

    def test_replay_is_deterministic_in_process(self):
        self.assertEqual(json.dumps(scen_stereo_right_unrectified()), json.dumps(scen_stereo_right_unrectified()))

    def test_positional_call_matches_keyword_call(self):
        self.assertEqual(json.dumps(scen_mono_positional()), json.dumps(scen_mono_full_body()))

    def test_deferred_mask_matches_the_mask_built_now(self):
        for mode in ("accurate", "fast", "geometric"):
            masks = []
            for defer in (False, True):
                slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG))
                world, norm = dancer(0.4)
                _, other = dancer(0.6, cx=0.7)
                seg = _Seg(seg_for([norm, other]))
                pf = _call(slot, world, norm, seg_mask_obj=seg, segmentation_mode=mode, defer_mask=defer,
                           is_crowded=True, other_norm_lm=other)
                if defer:
                    self.assertIsNone(pf.body_mask)
                    args = slot._deferred_mask_args
                    self.assertEqual(len(args), 9)
                    self.assertIs(args[0], seg)
                    self.assertIs(args[1], norm)
                    self.assertEqual(args[2:4], (320, 240))
                    self.assertIs(args[4], build_body_mask)
                    self.assertIs(args[5], other)
                    self.assertIs(args[6], True)
                    self.assertEqual(args[8], mode)
                    slot.finalize_deferred_mask(pf)
                    self.assertIsNone(slot._deferred_mask_args)
                masks.append(pf.body_mask)
            np.testing.assert_array_equal(masks[0], masks[1])

    def test_empty_other_norm_lms_overrides_other_norm_lm(self):
        slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG))
        world, norm = dancer(0.1)
        _, other = dancer(0.1, cx=0.7)
        _call(slot, world, norm, defer_mask=True, other_norm_lm=other, other_norm_lms=[])
        self.assertEqual(slot._deferred_mask_args[5], [])

    def test_small_space_mask_uses_the_seen_landmarks(self):
        slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG, small_space_assist_enabled=True))
        pf = None
        for i in range(12):
            world, norm = dancer(i / 30.0, per_m=0.8, hip_y=0.8, arm_up=1.0)
            pf = _call(slot, world, norm, defer_mask=True)
        self.assertIs(slot.last_norm_landmarks, norm)
        self.assertIs(slot._deferred_mask_args[1], norm)
        self.assertIsNot(pf.norm_landmarks, norm)

    def test_reid_swap_exchanges_the_probability_ema(self):
        from skalitz.vision.player_reid import MultiPlayerAssociator

        a, b = PlayerSlotState(0), PlayerSlotState(1)
        ea, eb = np.zeros((60, 80), np.float32), np.ones((240, 320), np.float32)
        a._seg_prob_ema, b._seg_prob_ema = ea, eb
        MultiPlayerAssociator._swap_slot_kinematics(a, b)
        self.assertIs(a._seg_prob_ema, eb)
        self.assertIs(b._seg_prob_ema, ea)



class TestReidSwapFollowsTheDancer(unittest.TestCase):
    """After a re-ID swap, a slot must continue exactly as if it had tracked its (new) dancer all along."""

    CFG = dict(BASE_CFG, energy_scale=0.6, energy_deadzone_deg=2.0, small_space_assist_enabled=True)

    @staticmethod
    def _pose(dancer_id, i):
        if dancer_id == "x":
            return dancer(i / 30.0, cx=0.32, per_m=0.42)
        return dancer(i / 30.0 + 0.37, cx=0.70, hip_y=0.60, per_m=0.36, arm_up=0.4)

    def _out(self, pf):
        return json.dumps([_f(pf.kinect_joints), _f(pf.body25["orientations"]), _f(pf.pixel_joints)])

    def test_swapped_slot_matches_a_slot_that_always_tracked_that_dancer(self):
        from skalitz.vision.player_reid import MultiPlayerAssociator

        with mock.patch("time.perf_counter", _Clock()):
            a, b = PlayerSlotState(0, 0.75, 1.75, dict(self.CFG)), PlayerSlotState(1, 0.75, 1.75, dict(self.CFG))
            ref_y = PlayerSlotState(0, 0.75, 1.75, dict(self.CFG))   # tracks Y from the start, as slot 0
            ref_x = PlayerSlotState(1, 0.75, 1.75, dict(self.CFG))   # tracks X from the start, as slot 1
            for i in range(20):   # inverted labels: slot 0 follows X, slot 1 follows Y
                _call(a, *self._pose("x", i))
                _call(b, *self._pose("y", i))
                _call(ref_y, *self._pose("y", i))
                _call(ref_x, *self._pose("x", i))
            MultiPlayerAssociator._swap_slot_kinematics(a, b)
            for i in range(20, 32):
                got_a, want_a = _call(a, *self._pose("y", i)), _call(ref_y, *self._pose("y", i))
                got_b, want_b = _call(b, *self._pose("x", i)), _call(ref_x, *self._pose("x", i))
                self.assertEqual(self._out(got_a), self._out(want_a), f"slot 0, frame {i}")
                self.assertEqual(self._out(got_b), self._out(want_b), f"slot 1, frame {i}")

    def test_per_dancer_filters_change_slots(self):
        from skalitz.vision.player_reid import MultiPlayerAssociator

        a, b = PlayerSlotState(0), PlayerSlotState(1)
        names = ("energy_scaler", "root_sway", "hand_quat_smoother", "conf_hold", "small_space")
        before = {n: (getattr(a, n), getattr(b, n)) for n in names}
        MultiPlayerAssociator._swap_slot_kinematics(a, b)
        for n in names:
            self.assertIs(getattr(a, n), before[n][1], n)
            self.assertIs(getattr(b, n), before[n][0], n)
        # HandAnchorFilter keeps no per-dancer state, so there is nothing of it to swap
        self.assertEqual(vars(a.hand_filter), vars(b.hand_filter))


class TestSilhouetteChildFollowsTheSlot(unittest.TestCase):
    """The silhouette child process's temporal state must follow the slot's: across a re-ID swap and a reset."""

    @staticmethod
    def _jobs(slots, frame, dancers):
        from skalitz.engine.player_slot import PlayerFrame

        jobs = []
        for slot, who in zip(slots, dancers, strict=True):
            _, norm = dancer(frame / 30.0, cx=0.44 if who == "x" else 0.58, per_m=0.42 if who == "x" else 0.36)
            seg = _Seg(cv2.GaussianBlur(seg_for([norm]), (21, 21), 0))
            args = (seg, norm, 320, 240, build_body_mask, None, False, None, "accurate")
            jobs.append((slot, PlayerFrame(slot_index=slot.slot_index, tracked=True), args))
        return jobs

    def test_child_masks_match_the_thread_after_swap_and_reset(self):
        from skalitz.engine.player_slot import compose_mask_jobs
        from skalitz.engine.silhouette_process import SilhouetteProcess
        from skalitz.vision.player_reid import MultiPlayerAssociator

        sp = SilhouetteProcess(max_slots=2)
        sp.start_async()
        try:
            for _ in range(3000):
                if sp.ready or sp._failed:
                    break
                import time
                time.sleep(0.02)
            self.assertTrue(sp.ready, "child process started")
            remote = [PlayerSlotState(0), PlayerSlotState(1)]
            local = [PlayerSlotState(0), PlayerSlotState(1)]
            order = ("x", "y")
            for frame in range(18):
                if frame == 6:
                    for pair in (remote, local):
                        MultiPlayerAssociator._swap_slot_kinematics(pair[0], pair[1])
                    order = ("y", "x")
                if frame == 12:
                    remote[0].reset_transient()
                    local[0].reset_transient()
                    order = ("x", "x")
                r_jobs, l_jobs = self._jobs(remote, frame, order), self._jobs(local, frame, order)
                compose_mask_jobs(r_jobs, silhouette_process=sp)
                compose_mask_jobs(l_jobs, silhouette_process=None)
                for k in range(2):
                    np.testing.assert_array_equal(r_jobs[k][1].body_mask, l_jobs[k][1].body_mask,
                                                  f"frame {frame}, slot {k}")
            self.assertGreaterEqual(sp.jobs_done, 18, "the child built them")
        finally:
            sp.close()


class TestSilhouetteMaskBuilder(unittest.TestCase):
    """The slot's mask methods are thin wrappers over SilhouetteMaskBuilder (skalitz.vision.body_mask)."""

    def test_builder_gives_the_same_bytes_as_the_slot_wrappers(self):
        from skalitz.vision.body_mask import SilhouetteMaskBuilder

        slot, builder = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG)), SilhouetteMaskBuilder()
        _, me = dancer(0.2)
        _, other = dancer(0.5, cx=0.66)
        seq = [("fast", {}), ("fast", {}), ("accurate", {}), ("accurate", {"is_crowded": True, "other_norm_lm": [other]}),
               ("accurate", {"stereo_bg_mask": _bg_block()}), ("geometric", {}), ("fast", {"is_crowded": True,
                                                                                      "other_norm_lm": other})]
        for k, (mode, kw) in enumerate(seq):
            seg = _Seg(seg_for([me, other], shape=(256, 256), ndim3=bool(k % 2)))
            a = slot._build_player_mask(seg_mask_obj=seg, norm_lm=me, mw=320, mh=240,
                                        build_body_mask_fn=build_body_mask, segmentation_mode=mode, **kw)
            b = builder.build(seg_mask_obj=seg, norm_lm=me, mw=320, mh=240, build_body_mask_fn=build_body_mask,
                              segmentation_mode=mode, **kw)
            np.testing.assert_array_equal(a, b)
            if slot._seg_prob_ema is None:
                self.assertIsNone(builder._seg_prob_ema)
            else:
                np.testing.assert_array_equal(slot._seg_prob_ema, builder._seg_prob_ema)
        self.assertIs(slot._seg_prob_ema, slot.mask_builder._seg_prob_ema)
        self.assertEqual((PlayerSlotState.FAST_MASK_W, PlayerSlotState.FAST_MASK_H),
                         (SilhouetteMaskBuilder.FAST_MASK_W, SilhouetteMaskBuilder.FAST_MASK_H))
        self.assertIs(PlayerSlotState._unpack_other_lms(other)[0], other)

    def test_slot_state_names_still_write_through_to_the_builder(self):
        slot = PlayerSlotState(0)
        ema = np.zeros((60, 80), np.float32)
        slot._seg_prob_ema = ema
        self.assertIs(slot.mask_builder._seg_prob_ema, ema)
        slot.reset()
        self.assertIsNone(slot.mask_builder._seg_prob_ema)
        slot._warned_seg_err = True
        self.assertTrue(slot.mask_builder._warned_seg_err)

    def test_silhouette_child_imports_only_the_mask_code(self):
        import subprocess

        code = ("import sys; import skalitz.engine.silhouette_process as sp; "
                "from skalitz.vision.body_mask import SilhouetteMaskBuilder, build_body_mask; "
                "bad = [m for m in ('skalitz.engine.player_slot', 'skalitz.kinematics.pose_filters', "
                "'skalitz.kinematics.calibration') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT_DIR), capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)



class TestRetiredConfigKeys(unittest.TestCase):
    """Keys of removed features leave DEFAULT_CONFIG and config.json and are stripped from old user files."""

    RETIRED = ("limb_angle_filter_enabled", "unified_estimator_enabled", "phone_cam_processing_mode", "auto_calibrate",
               "launch_pscam_tray", "camera_x_smoothing")

    def test_retired_keys_are_gone_and_stripped_on_load(self):
        from sensor.config_manager import ConfigManager, DEFAULT_CONFIG

        template = json.loads((ROOT_DIR / "config.json").read_text(encoding="utf-8"))
        old_file = dict.fromkeys(self.RETIRED, True)
        old_file["energy_scale"] = 0.8
        clean = ConfigManager._sanitize_loaded_config(old_file)
        for key in self.RETIRED:
            self.assertNotIn(key, DEFAULT_CONFIG)
            self.assertNotIn(key, template)
            self.assertNotIn(key, clean)
        self.assertEqual(clean["energy_scale"], 0.8)

    def test_slot_has_no_limb_angle_filter(self):
        slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG, limb_angle_filter_enabled=True))
        self.assertFalse(hasattr(slot, "angle_filter"))
        import skalitz.kinematics.energy_scale as es
        self.assertFalse(hasattr(es, "LimbAngleTremorFilter"))

    def test_unified_estimator_always_runs(self):
        from skalitz.kinematics.skeleton_estimator import UnifiedSkeletonEstimator

        for cfg in ({}, {"unified_estimator_enabled": False}):
            slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG, **cfg))
            self.assertIsInstance(slot.smoother, UnifiedSkeletonEstimator)
            self.assertTrue(slot.calibrator.uncertainty_fusion)
            slot.update_config(cfg={"unified_estimator_enabled": False}, target_height_m=1.6)
            self.assertIsInstance(slot.smoother, UnifiedSkeletonEstimator)
            self.assertTrue(slot.calibrator.uncertainty_fusion)
        # a hand-edited false key no longer brings back the old chain (body_cache.constrain / arm_ik.solve)
        slot = PlayerSlotState(0, 0.75, 1.75, dict(BASE_CFG, unified_estimator_enabled=False))
        with mock.patch.object(slot.body_cache, "constrain", side_effect=AssertionError("legacy chain")), \
                mock.patch.object(slot.arm_ik, "solve", side_effect=AssertionError("legacy chain")):
            for i in range(5):
                world, norm = dancer(i / 30.0)
                self.assertTrue(_call(slot, world, norm).tracked)


if __name__ == "__main__":
    unittest.main()
