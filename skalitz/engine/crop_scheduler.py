"""
Skalitz Tracking Engine — Crop Scheduling, Close-Dancer Padding & Partner Rescue.

Mixin extracted from `skalitz/engine/tracker.py` (100% backend-agnostic, zero mediapipe/Qt/Win32).
Manages quantized hysteresis stage boxes, side-by-side 2P split crops, fair-share 3P/4P checkerboard
crops, newcomer seed crop plans, masked 2P partner rescue, zoomed-out close-dancer padding, and
crop-to-full-frame landmark/segmentation remapping.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from skalitz.engine.game_slots import _landmark_height
from skalitz.engine.player_slot import PlayerSlotState
from skalitz.kinematics.landmarks import LEFT_SHOULDER, RIGHT_SHOULDER
from skalitz.logging_bridge import log_throttled
from skalitz.types import (
    RawPoseDetection,
    backend_crop_lane_ensurer,
    backend_has_crops,
    backend_relay_lanes,
    backend_takes_bgr_crops,
)
from skalitz.vision.player_reid import compute_bbox_iou


class _RemappedLandmark:
    """Lightweight normalized landmark remapped from Dynamic Body ROI crop back to full-frame [0..1]."""

    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float, visibility: float, presence: float) -> None:
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence


class _RemappedSegMask:
    """Lightweight wrapper presenting a full-frame pasted float32 segmentation map with `.numpy_view()`."""

    __slots__ = ("_arr",)

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def numpy_view(self) -> np.ndarray:
        return self._arr


@dataclass
class PendingRelayJob:
    """In-flight 1P/2P MediaPipe Relay job awaiting FIFO completion in `finalize_relay_job`."""

    future: Any
    frame_bgr: np.ndarray
    frame_left: Optional[np.ndarray]
    sample_bgr: Optional[np.ndarray]
    primary_eye: str
    w: int
    h: int
    roi_box: Optional[Tuple[float, float, float, float]]
    dt_infer: Optional[float]
    now_perf: float
    capture_ts: Optional[float]
    t_infer_start: float
    is_acquiring_empty_room: bool
    # True for a pipelined 2P job: the future holds both players' crop results, not a frame's detections
    duo_crops: bool = False


class TrackerCropSchedulerMixin:
    """
    Crop scheduling, partner rescue, close-dancer padding, and crop remapping for SkalitzTracker.

    The annotations below declare what this mixin needs from its host and which state it owns. They are
    annotations only (no values, so no class attributes are created): SkalitzTracker.__init__ sets every
    one of them, and tests/test_refactor_characterization.py checks that it does.
    """

    # Host contract (SkalitzTracker.__init__; _squad_seed / _squad_seed_frames belong to the probe mixin)
    cfg: Dict[str, Any]
    max_players: int
    slots: List[PlayerSlotState]
    backend: Any
    associator: Any
    frame_index: int
    segmentation_mode: str
    _path_counts: Dict[str, int]
    _squad_seed: List[Any]
    _squad_seed_frames: int
    # Host methods and class constants this mixin calls or reads
    _CROP_HOST_METHODS = (
        "_crops_ready",                 # SkalitzTracker
        "_next_monotonic_timestamp",    # SkalitzTracker
        "_shoulder_centre",             # TrackerGameSlotsMixin
        "_tracked_slot_indices",        # TrackerProbeAndIdleMixin
        "_maybe_probe_second_player",   # TrackerProbeAndIdleMixin
        "_newcomer_gap",                # TrackerProbeAndIdleMixin (and NEWCOMER_GAP_MIN)
        "_probe_newcomers",             # TrackerProbeAndIdleMixin
        "_seed_second_dancer",          # TrackerProbeAndIdleMixin
    )
    _CROP_HOST_CONSTANTS = ("MASK_INTERNAL_W", "MASK_INTERNAL_H", "NEWCOMER_GAP_MIN")

    # Owned state (initialized in SkalitzTracker.__init__)
    _roi_box: Optional[Tuple[float, float, float, float]]
    _active_roi_box: Optional[Tuple[float, float, float, float]]
    _roi_oversize_streak: int
    _slot_stage_rois: List[Optional[Tuple[float, float, float, float]]]
    _slot_roi_oversize: List[int]
    _parallel_2p_miss_cooldown: int
    _slot_crop_credit: List[float]
    _duo_lane: int
    _close_pad_on: bool
    _close_pad_streak: int
    _close_pad_lost_at: Optional[float]
    # Created on first use, read through getattr with a default: never give them a class-level value
    # (getattr(self, "_close_pad_since", now) defaults to `now`; None there would raise TypeError)
    _CROP_LAZY_STATE = ("_close_pad_since", "_rescue_buf")

    # 3P/4P crop scheduling: any two tracked players' crops overlapping more than CB_CROSSOVER_IOU is a
    # crossover, which takes the full-picture search
    CB_CROSSOVER_IOU = 0.45
    DUO_SPLIT_MARGIN = 0.03  # each 2P crop may reach this far past the line between the two dancers

    # Partner rescue (2P-4P): when the whole-picture search lacks a followed dancer (two people close together
    # read as one), everybody found is painted over and the missing one is searched in a crop where they were
    # last seen, one per frame
    RESCUE_WAIT_S = 0.12
    RESCUE_PAD_X = 0.10
    RESCUE_PAD_Y = 0.08
    RESCUE_MIN_W = 0.30
    RESCUE_MIN_H = 0.50
    RESCUE_MIN_GAP = 0.5        # shoulder widths between two people at least (_same_spot)
    _BODY_SEGMENTS = (
        (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 25), (25, 27),
        (24, 26), (26, 28), (11, 12), (23, 24), (15, 19), (16, 20), (27, 31), (28, 32),
    )

    CLOSE_PAD = 0.25
    CLOSE_PAD_ON_H = 1.15
    CLOSE_PAD_OFF_H = 0.95
    CLOSE_PAD_FRAMES = 3
    CLOSE_PAD_LOST_S = 1.5
    CLOSE_PAD_MIN_ON_S = 1.0  # each switch rescales the picture and MediaPipe must find the dancer again

    @staticmethod
    def _compute_hysteresis_stage_box(
        norm_lm: Any,
        prev_box: Optional[Tuple[float, float, float, float]],
        oversize_streak: int,
        *,
        min_w: float = 0.46,
        min_h: float = 0.56,
        pad_x_min: float = 0.20,
        pad_y_min: float = 0.14,
        safe_margin_frac: float = 0.09,
        max_area_skip: float = 0.88,
    ) -> Tuple[Optional[Tuple[float, float, float, float]], int]:
        """
        Computes a quantized, rock-steady stage ROI `(rx0, ry0, rx1, ry1)` around `norm_lm`.
        Unlike a per-frame sliding crop (which resets MediaPipe RunningMode.VIDEO's internal
        ROI tracker and retriggers pose_detector.tflite), this box stays 100% FROZEN (0 px drift)
        as long as all visible landmarks remain inside its inner safe margin.
        """
        if not norm_lm or len(norm_lm) < 25:
            return None, 0

        xs = []
        ys = []
        for lm in norm_lm:
            vis = float(getattr(lm, "visibility", 1.0))
            pres = float(getattr(lm, "presence", 1.0))
            if min(vis, pres) >= 0.30:
                xs.append(max(0.0, min(1.0, float(lm.x))))
                ys.append(max(0.0, min(1.0, float(lm.y))))
        if len(xs) < 6:
            return None, 0

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        bw = max(0.08, max_x - min_x)
        bh = max(0.15, max_y - min_y)

        # Ideal generous athletic box (never clips fast swings, kicks, jumps, or floor squats)
        pad_x = max(pad_x_min, bw * 0.52)
        pad_y = max(pad_y_min, bh * 0.28)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        target_w = min(1.0, max(min_w, bw + 2.0 * pad_x))
        target_h = min(1.0, max(min_h, bh + 2.0 * pad_y))
        ideal_x0 = max(0.0, min(1.0 - target_w, cx - 0.5 * target_w))
        ideal_y0 = max(0.0, min(1.0 - target_h, cy - 0.5 * target_h))
        ideal_x1 = min(1.0, ideal_x0 + target_w)
        ideal_y1 = 1.0 if max_y >= 0.65 else min(1.0, ideal_y0 + target_h)
        ideal_area = max(1e-4, (ideal_x1 - ideal_x0) * (ideal_y1 - ideal_y0))

        # Hysteresis hold: freeze previous box completely while dancer stays comfortably inside
        if prev_box is not None:
            px0, py0, px1, py1 = prev_box
            pw = max(1e-4, px1 - px0)
            ph = max(1e-4, py1 - py0)
            mx = pw * safe_margin_frac
            my = ph * safe_margin_frac
            inside_x = (min_x >= px0 + mx or px0 <= 0.002) and (max_x <= px1 - mx or px1 >= 0.998)
            inside_y = (min_y >= py0 + my or py0 <= 0.002) and (max_y <= py1 - my or py1 >= 0.998)
            if inside_x and inside_y:
                prev_area = pw * ph
                if prev_area > ideal_area * 2.15:
                    oversize_streak += 1
                else:
                    oversize_streak = 0
                if oversize_streak < 45:
                    if prev_area >= max_area_skip:
                        return None, 0
                    return prev_box, oversize_streak

        # Quantize box to 2% grid steps for clean integer snapping and stability
        q = 0.02
        qx0 = max(0.0, math.floor(ideal_x0 / q) * q)
        qy0 = max(0.0, math.floor(ideal_y0 / q) * q)
        qx1 = min(1.0, math.ceil(ideal_x1 / q) * q)
        qy1 = 1.0 if ideal_y1 >= 0.98 else min(1.0, math.ceil(ideal_y1 / q) * q)
        if (qx1 - qx0) * (qy1 - qy0) >= max_area_skip:
            return None, 0
        return (qx0, qy0, qx1, qy1), 0

    def _compute_dynamic_body_roi(self) -> Optional[Tuple[float, float, float, float]]:
        """1P Stage Focus crop was removed; always runs full-frame to preserve full camera FOV."""
        self._roi_box = None
        self._roi_oversize_streak = 0
        return None

    def _checkerboard_counts_cooldown(self) -> bool:
        """
        3P/4P: `_compute_checkerboard_crops` runs first on every synchronous frame (same backend checks) and
        counts the crop-miss cooldown down there, so the 2P crop check that follows in that frame must not
        count it again (the 4 full-picture frames after a miss would be 2). A miss found by the checkerboard
        sets the cooldown in that frame, after the checkerboard's own check: the 2P check leaves it at 4 too.
        """
        return self.max_players >= 3 and bool(self.cfg.get("checkerboard_4p_enabled", True))

    def _compute_parallel_2p_crops(self) -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Returns 2 hysteresis-stabilized per-player crop boxes for Parallel 2P MediaPipe inference
        when both players are actively tracked, non-coasting, and horizontally well-separated.
        Returns None to fall back transparently to full-frame `num_poses=2` during acquisition,
        crossovers, or close overlap.
        """
        if self.max_players < 2 or not bool(self.cfg.get("parallel_2p_enabled", True)):
            return None
        if not backend_has_crops(self.backend) or not self._crops_ready():
            return None
        if getattr(self, "_parallel_2p_miss_cooldown", 0) > 0:
            if not self._checkerboard_counts_cooldown():
                self._parallel_2p_miss_cooldown -= 1
            return None
        if getattr(self.associator, "was_crowded", False):
            return None

        if self.max_players == 2:
            pair = [0, 1]
        else:
            # 3P/4P: this path serves exactly 2 dancers in view, and not while a third is being acquired
            pair = self._tracked_slot_indices()
            if len(pair) != 2:
                return None
        s0, s1 = self.slots[pair[0]], self.slots[pair[1]]
        if (
            not s0.is_currently_tracked
            or not s1.is_currently_tracked
            or s0.last_norm_landmarks is None
            or s1.last_norm_landmarks is None
            or len(s0.last_norm_landmarks) < 25
            or len(s1.last_norm_landmarks) < 25
        ):
            self._slot_stage_rois = [None] * 4
            self._slot_roi_oversize = [0] * 4
            return None

        # Check horizontal shoulder separation to stay on full-frame during crossovers/hugs
        cx0 = 0.5 * (float(s0.last_norm_landmarks[LEFT_SHOULDER].x) + float(s0.last_norm_landmarks[RIGHT_SHOULDER].x))
        cx1 = 0.5 * (float(s1.last_norm_landmarks[LEFT_SHOULDER].x) + float(s1.last_norm_landmarks[RIGHT_SHOULDER].x))
        if abs(cx0 - cx1) < 0.20:
            return None

        boxes: List[Tuple[float, float, float, float]] = []
        for idx, slot in zip(pair, (s0, s1), strict=True):
            box, ov = self._compute_hysteresis_stage_box(
                slot.last_norm_landmarks,
                self._slot_stage_rois[idx],
                self._slot_roi_oversize[idx],
                min_w=0.38,
                min_h=0.56,
                pad_x_min=0.14,
                pad_y_min=0.14,
                safe_margin_frac=0.08,
                max_area_skip=0.95,
            )
            self._slot_stage_rois[idx] = box
            self._slot_roi_oversize[idx] = ov
            if box is None:
                return None
            boxes.append(box)
        boxes = self._split_duo_boxes(boxes, (s0.last_norm_landmarks, s1.last_norm_landmarks))
        if boxes is None:
            return None

        # Reject parallel crops if the two crop boxes overlap heavily (crossover imminent)
        a, b = boxes[0], boxes[1]
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            area_a = max(1e-4, (a[2] - a[0]) * (a[3] - a[1]))
            area_b = max(1e-4, (b[2] - b[0]) * (b[3] - b[1]))
            iou = inter / max(1e-4, area_a + area_b - inter)
            if iou > self.CB_CROSSOVER_IOU:
                return None

        return boxes

    def _rescue_lost_partner(self, frame_bgr: Any, timestamp_ms: int, result: Any) -> Any:
        """
        Returns `result` plus one followed dancer it lacks, when a crop where they were last seen shows them once
        everybody found is painted over. With one dancer followed and only somebody else found, this tells two
        people (both stay in `result`, and the other one is taken in as a newcomer) from one who changed place.
        A newcomer found while a dancer seen RESCUE_WAIT_S ago is still missing waits: they would get that dancer's slot.
        """
        try:
            dets = list(result or [])
            if (
                not dets or frame_bgr is None or not bool(self.cfg.get("partner_rescue_enabled", True))
                or self.backend is None or not backend_has_crops(self.backend) or not self._crops_ready()
            ):
                return result
            tracked = [i for i in self._tracked_slot_indices() if self.slots[i].last_norm_landmarks is not None]
            found = [self._shoulder_centre(d.norm_landmarks) for d in dets]
            last = {i: self._shoulder_centre(self.slots[i].last_norm_landmarks) for i in tracked}
            if any(c is None for c in found) or any(c is None for c in last.values()):
                return result
            owner = self._dancers_found(found, last)
            unseen = {
                i: float(getattr(self.slots[i], "_dt_since_detection", 0.0) or 0.0) for i in tracked if i not in owner
            }
            if not unseen:
                return result
            # One crop per frame, for the longest unseen; on the same spot as somebody found there is nobody to look for
            far = [i for i in unseen if not any(self._same_spot(c, last[i]) for c in found)]
            idx = max(far, key=unseen.get, default=None)
            again = None if idx is None else self._search_where_last_seen(frame_bgr, timestamp_ms, idx, dets, found)
            if again is not None:
                del unseen[idx]
                self._path_counts["rescue"] = self._path_counts.get("rescue", 0) + 1
                log_throttled(
                    "partner_rescue", "INFO", "TRACKING_2P",
                    f"P{idx + 1} re-found with a masked crop (people close together read as one).",
                    interval_s=10.0,
                )
                if len(tracked) == 1 and self._squad_seed_frames <= 0:
                    newcomers = self._probe_newcomers(dets)
                    if newcomers:
                        self._seed_second_dancer(
                            time.perf_counter(), newcomers, "two people found where one was followed"
                        )
            waits = min(unseen.values(), default=self.RESCUE_WAIT_S) < self.RESCUE_WAIT_S
            mine = [found[j] for j in owner.values()]
            dets = [   # a second pose on a dancer already found is nobody new
                d for j, d in enumerate(dets)
                if j in owner.values() or not (waits or any(self._same_spot(found[j], c) for c in mine))
            ]
            return dets + ([again] if again is not None else [])
        except Exception as exc:
            log_throttled("partner_rescue_err", "WARN", "TRACKING_2P", f"Partner rescue skipped: {exc}", interval_s=30.0)
            return result

    def _same_spot(self, a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
        """Whether two shoulder centres (x, y, width) are too close to be two people."""
        return math.hypot(a[0] - b[0], a[1] - b[1]) < self.RESCUE_MIN_GAP * max(a[2], b[2], 1e-3)

    def _search_where_last_seen(
        self, frame_bgr: Any, timestamp_ms: int, idx: int, dets: List[Any], found: List[Tuple[float, float, float]]
    ) -> Optional[RawPoseDetection]:
        """Slot `idx`'s dancer in a crop where they were last seen, with everybody found painted over."""
        box = self._rescue_box(self.slots[idx].last_norm_landmarks)
        if box is None:
            return None
        buf = getattr(self, "_rescue_buf", None)
        if buf is None or buf.shape != frame_bgr.shape:
            buf = np.empty_like(frame_bgr)
            self._rescue_buf = buf
        np.copyto(buf, frame_bgr)
        for det, c in zip(dets, found, strict=True):
            self._paint_over(buf, det.norm_landmarks, c[2])
        if backend_takes_bgr_crops(self.backend):
            crop_out = self.backend.detect_video_crops(
                buf, timestamp_ms, [box], max_crop_w=256, src_is_bgr=True, slot_indices=[idx]
            )
        else:
            crop_out = self.backend.detect_video_crops(
                cv2.cvtColor(buf, cv2.COLOR_BGR2RGB), timestamp_ms, [box], slot_indices=[idx]
            )
        if not crop_out or crop_out[0][0] is None:
            return None
        det, snapped = crop_out[0]
        r_nlm, r_seg = self._remap_crop_detection(det.norm_landmarks, det.segmentation_mask, snapped)
        got = self._shoulder_centre(r_nlm)
        if got is None or any(self._same_spot(got, c) for c in found):
            return None
        return RawPoseDetection(world_landmarks=det.world_landmarks, norm_landmarks=r_nlm, segmentation_mask=r_seg)

    def _dancers_found(
        self, found: List[Tuple[float, float, float]], last: Dict[int, Tuple[float, float, float]]
    ) -> Dict[int, int]:
        """Which of the `found` shoulder centres is each followed dancer's: {slot: index}, the nearest pairs first."""
        owner: Dict[int, int] = {}
        for dist, j, i in sorted(
            (math.hypot(c[0] - k[0], c[1] - k[1]), j, i) for j, c in enumerate(found) for i, k in last.items()
        ):
            if dist > self._newcomer_gap(found[j][2], last[i][2]):
                break   # somebody else, or a dancer who changed place
            if i not in owner and j not in owner.values():
                owner[i] = j
        return owner

    def _paint_over(self, img: np.ndarray, lms: Any, shoulder_w: float) -> None:
        """Paints a body (limbs, torso, head) grey."""
        h, w = img.shape[:2]
        thick = max(6, int(0.75 * shoulder_w * w))
        pts = {}
        for k in range(min(33, len(lms))):
            lm = lms[k]
            if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.3:
                pts[k] = (int(float(lm.x) * w), int(float(lm.y) * h))
        for a, b in self._BODY_SEGMENTS:
            if a in pts and b in pts:
                cv2.line(img, pts[a], pts[b], (114, 114, 114), thick)
        torso = [pts[k] for k in (11, 12, 24, 23) if k in pts]
        if len(torso) == 4:
            cv2.fillConvexPoly(img, np.array(torso, np.int32), (114, 114, 114))
        if 0 in pts:
            cv2.circle(img, pts[0], max(4, int(0.6 * shoulder_w * w)), (114, 114, 114), -1)

    def _rescue_box(self, lms: Any) -> Optional[Tuple[float, float, float, float]]:
        pts = [
            (float(lm.x), float(lm.y)) for lm in lms
            if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.3
        ]
        if len(pts) < 6:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1 = min(xs) - self.RESCUE_PAD_X, max(xs) + self.RESCUE_PAD_X
        y0, y1 = min(ys) - self.RESCUE_PAD_Y, max(ys) + self.RESCUE_PAD_Y
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(x1 - x0, self.RESCUE_MIN_W), max(y1 - y0, self.RESCUE_MIN_H)
        x0, x1 = max(0.0, cx - bw / 2), min(1.0, cx + bw / 2)
        y0, y1 = max(0.0, cy - bh / 2), min(1.0, cy + bh / 2)
        if x1 - x0 < 0.1 or y1 - y0 < 0.1:
            return None
        return (x0, y0, x1, y1)

    @classmethod
    def _split_duo_boxes(
        cls, boxes: List[Tuple[float, float, float, float]], lms_pair: Tuple[Any, Any]
    ) -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Cuts two side-by-side 2P crops at the line halfway between the dancers (plus DUO_SPLIT_MARGIN).
        The stage box pads each side by half the body width, so two dancers a normal distance apart got
        crops overlapping past the crossover limit and the frame went to the slow full-picture search,
        which cannot see dancers far from the camera. A crop never cuts into its own dancer's landmarks.
        When the dancers' own extents overlap the boxes come back as they were.
        """
        ext = []
        for lms in lms_pair:
            xs = [
                float(lm.x) for lm in lms
                if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.30
            ]
            if len(xs) < 6:
                return list(boxes)
            ext.append((max(0.0, min(xs)), min(1.0, max(xs))))
        left, right = (0, 1) if ext[0][0] + ext[0][1] <= ext[1][0] + ext[1][1] else (1, 0)
        gap_lo, gap_hi = ext[left][1], ext[right][0]
        if gap_hi <= gap_lo:
            return list(boxes)  # hands overlapping: no line to cut at, the overlap limit decides
        mid = round(0.5 * (gap_lo + gap_hi) / 0.02) * 0.02
        m = cls.DUO_SPLIT_MARGIN
        out = list(boxes)
        lb, rb = out[left], out[right]
        out[left] = (lb[0], lb[1], max(min(lb[2], mid + m), min(1.0, gap_lo + 0.02)), lb[3])
        out[right] = (min(max(rb[0], mid - m), max(0.0, gap_hi - 0.02)), rb[1], rb[2], rb[3])
        return out

    def _compute_checkerboard_crops(
        self,
    ) -> Optional[Tuple[List[int], List[Tuple[float, float, float, float]], List[int]]]:
        """
        Staggered crop scheduler for 3P/4P: 2 crops per frame on the 2 MediaPipe workers, shared out
        fairly, so every player gets the same rate of real updates; the others hold for that tick via
        inertial projection.
        Returns `(infer_slot_indices, infer_boxes, hold_slot_indices)` or `None` for full-frame.
        """
        if self.max_players < 3 or not bool(self.cfg.get("checkerboard_4p_enabled", True)):
            return None
        if not backend_has_crops(self.backend) or not self._crops_ready():
            return None
        if getattr(self, "_parallel_2p_miss_cooldown", 0) > 0:
            self._parallel_2p_miss_cooldown -= 1
            return None

        active_slots = self.slots[: self.max_players]
        tracked_indices = [
            idx
            for idx, sl in enumerate(active_slots)
            if (
                sl.is_currently_tracked
                and sl.last_norm_landmarks is not None
                and len(sl.last_norm_landmarks) >= 25
            )
        ]
        # Require at least 3 tracked dancers to enter checkerboard steady-state;
        # periodically run full-frame discovery every 30 frames if room isn't full yet.
        if len(tracked_indices) < 3:
            self._slot_stage_rois = [None] * 4
            self._slot_roi_oversize = [0] * 4
            return None
        if len(tracked_indices) < self.max_players and (self.frame_index % 30 == 0 or self._squad_seed_frames > 0):
            return None

        boxes: Dict[int, Tuple[float, float, float, float]] = {}
        for idx in tracked_indices:
            box, ov = self._compute_hysteresis_stage_box(
                active_slots[idx].last_norm_landmarks,
                self._slot_stage_rois[idx],
                self._slot_roi_oversize[idx],
                min_w=0.26,
                min_h=0.52,
                pad_x_min=0.09,
                pad_y_min=0.12,
                safe_margin_frac=0.07,
                max_area_skip=0.95,
            )
            self._slot_stage_rois[idx] = box
            self._slot_roi_oversize[idx] = ov
            if box is None:
                return None
            boxes[idx] = box

        # Each crop's result goes straight to its slot: a box holding another dancer's shoulders could hand
        # that slot the other dancer's pose, so it is a crossover too, whatever the IoU
        centres = {}
        for idx in tracked_indices:
            lm = active_slots[idx].last_norm_landmarks
            centres[idx] = (
                0.5 * (float(lm[LEFT_SHOULDER].x) + float(lm[RIGHT_SHOULDER].x)),
                0.5 * (float(lm[LEFT_SHOULDER].y) + float(lm[RIGHT_SHOULDER].y)),
            )

        def holds(box: Tuple[float, float, float, float], c: Tuple[float, float]) -> bool:
            return box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]

        crossing = {
            idx
            for i_pos, ia in enumerate(tracked_indices)
            for ib in tracked_indices[i_pos + 1:]
            if (
                compute_bbox_iou(boxes[ia], boxes[ib]) > self.CB_CROSSOVER_IOU
                or holds(boxes[ia], centres[ib])
                or holds(boxes[ib], centres[ia])
            )
            for idx in (ia, ib)
        }
        if crossing:
            # A crossover is decided per frame: the crossing players' boxes start over, so a later frame
            # builds them from the landmarks again (the hysteresis would keep boxes built with the arms out
            # frozen while the body stays inside, and this scene on the full picture for good)
            for idx in crossing:
                self._slot_stage_rois[idx] = None
                self._slot_roi_oversize[idx] = 0
            return None

        credit = self._slot_crop_credit
        share = 2.0 / float(len(tracked_indices))
        for idx in range(len(credit)):
            if idx in boxes:
                credit[idx] = min(2.0, credit[idx] + share)
            else:
                credit[idx] = 1.0   # a player found again gets a crop on the next frame
        infer_indices = sorted(tracked_indices, key=lambda i: (-credit[i], i))[:2]
        for idx in infer_indices:
            credit[idx] -= 1.0
        hold_indices = [idx for idx in range(self.max_players) if idx not in infer_indices]
        infer_boxes: List[Tuple[float, float, float, float]] = [boxes[idx] for idx in infer_indices]
        return infer_indices, infer_boxes, hold_indices

    def _remap_crop_detection(self, norm_lm, seg_obj, roi_box: Tuple[float, float, float, float]):
        """Remaps cropped MediaPipe 2D landmarks & neural segmentation mask back to full-frame coords."""
        rx0, ry0, rx1, ry1 = roi_box
        rw = max(1e-4, rx1 - rx0)
        rh = max(1e-4, ry1 - ry0)
        remapped_lm = [
            _RemappedLandmark(
                x=rx0 + float(lm.x) * rw,
                y=ry0 + float(lm.y) * rh,
                z=float(lm.z),
                visibility=float(getattr(lm, "visibility", 1.0)),
                presence=float(getattr(lm, "presence", 1.0)),
            )
            for lm in norm_lm
        ]

        remapped_seg = seg_obj
        seg_mode = getattr(self, "segmentation_mode", "accurate")
        if seg_mode == "geometric":
            remapped_seg = None
        elif seg_obj is not None:
            try:
                seg_view = seg_obj.numpy_view()
                if seg_view.ndim == 3:
                    seg_view = seg_view[:, :, 0]
                if seg_mode == "fast":
                    mw, mh = PlayerSlotState.FAST_MASK_W, PlayerSlotState.FAST_MASK_H
                else:
                    mw, mh = self.MASK_INTERNAL_W, self.MASK_INTERNAL_H
                full_prob = np.zeros((mh, mw), dtype=np.float32)
                if 0.0 <= rx0 and rx1 <= 1.0 and 0.0 <= ry0 and ry1 <= 1.0:
                    x0 = max(0, min(mw - 1, int(round(rx0 * mw))))
                    x1 = max(x0 + 1, min(mw, int(round(rx1 * mw))))
                    y0 = max(0, min(mh - 1, int(round(ry0 * mh))))
                    y1 = max(y0 + 1, min(mh, int(round(ry1 * mh))))
                    patch = cv2.resize(seg_view, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                    full_prob[y0:y1, x0:x1] = patch
                else:
                    # Box reaching past the picture (zoomed-out relay): scale the whole map, keep what lies inside
                    px0, py0 = int(round(rx0 * mw)), int(round(ry0 * mh))
                    pw = max(1, int(round((rx1 - rx0) * mw)))
                    ph = max(1, int(round((ry1 - ry0) * mh)))
                    patch = cv2.resize(seg_view, (pw, ph), interpolation=cv2.INTER_LINEAR)
                    fx0, fy0 = max(0, px0), max(0, py0)
                    fx1, fy1 = min(mw, px0 + pw), min(mh, py0 + ph)
                    if fx1 > fx0 and fy1 > fy0:
                        full_prob[fy0:fy1, fx0:fx1] = patch[fy0 - py0:fy1 - py0, fx0 - px0:fx1 - px0]
                remapped_seg = _RemappedSegMask(full_prob)
            except Exception:
                remapped_seg = seg_obj

        return remapped_lm, remapped_seg

    def _close_pad_box(self, now: float) -> Optional[Tuple[float, float, float, float]]:
        """The relay's padded box in frame coordinates (beyond 0-1), or None for the plain picture."""
        if not bool(self.cfg.get("close_dancer_padding", False)):
            self._close_pad_on = False
            return None
        heights = [
            _landmark_height(s.last_norm_landmarks) for s in self.slots[: self.max_players]
            if s.is_currently_tracked and s.last_norm_landmarks is not None
        ]
        if heights:
            self._close_pad_lost_at = None
            tallest = max(heights)
            if not self._close_pad_on:
                self._close_pad_streak = self._close_pad_streak + 1 if tallest >= self.CLOSE_PAD_ON_H else 0
                if self._close_pad_streak >= self.CLOSE_PAD_FRAMES:
                    self._close_pad_on = True
                    self._close_pad_since = now
                    self._close_pad_streak = 0
                    log_throttled(
                        "close_pad_on", "INFO", "TRACKING",
                        "Dancer very close to the camera: showing MediaPipe a zoomed-out picture.",
                        interval_s=20.0,
                    )
            elif tallest < self.CLOSE_PAD_OFF_H and now - getattr(self, "_close_pad_since", now) >= self.CLOSE_PAD_MIN_ON_S:
                self._close_pad_on = False
        elif self._close_pad_on:
            if self._close_pad_lost_at is None:
                self._close_pad_lost_at = now
            elif now - self._close_pad_lost_at > self.CLOSE_PAD_LOST_S:
                self._close_pad_on = False
                self._close_pad_lost_at = None
        if not self._close_pad_on:
            return None
        p = self.CLOSE_PAD
        return (-p, -p, 1.0 + p, 1.0 + p)

    def _pad_into_border(self, buf: np.ndarray) -> None:
        """Shrinks `buf` in place to 1/(1+2*CLOSE_PAD) of its size, centred in a grey border."""
        bh, bw = buf.shape[:2]
        k = 1.0 / (1.0 + 2.0 * self.CLOSE_PAD)
        sw, sh = max(2, int(round(bw * k))), max(2, int(round(bh * k)))
        small = cv2.resize(buf, (sw, sh), interpolation=cv2.INTER_AREA)
        x0, y0 = (bw - sw) // 2, (bh - sh) // 2
        buf[:] = 114
        buf[y0:y0 + sh, x0:x0 + sw] = small

    def _prepare_duo_crop_job(
        self,
        frame_bgr: np.ndarray,
        frame_left: Optional[np.ndarray],
        primary_eye: str,
        capture_ts: Optional[float],
    ) -> Optional[PendingRelayJob]:
        """
        2P with both dancers tracked apart: sends both crops of this frame to the next crop lane and
        returns at once, so frame N+1 infers while frame N is post-processed (as the 1P relay does).
        None sends the frame down the synchronous 2P path: crossovers, acquisition, a recent crop miss.
        """
        backend = self.backend
        submit = getattr(backend, "submit_video_crops", None)
        if (
            submit is None
            or not backend_takes_bgr_crops(backend)
            or not bool(self.cfg.get("pipelined_2p_enabled", True))
            or self._parallel_2p_miss_cooldown > 0  # the synchronous path counts it down
        ):
            return None
        lanes = backend_relay_lanes(backend)
        ensure = backend_crop_lane_ensurer(backend)
        if ensure is not None and not ensure(lanes):
            return None
        boxes = self._compute_parallel_2p_crops()
        if boxes is None:
            return None
        h, w = frame_bgr.shape[:2]
        t_infer_start = time.perf_counter()
        clocks = (self.last_infer_perf, self._last_capture_ts)
        timestamp_ms, dt_infer, now_perf = self._next_monotonic_timestamp(capture_ts=capture_ts)
        self._light_crops(frame_bgr)
        lane = self._duo_lane % lanes
        try:
            fut = submit(frame_bgr, timestamp_ms, boxes, lane, max_crop_w=256)
        except Exception:
            fut = None
        if fut is None:
            self.last_infer_perf, self._last_capture_ts = clocks  # the synchronous path measures this frame again
            return None
        self._duo_lane = (lane + 1) % lanes
        self._active_roi_box = None
        self._path_counts["duo"] += 1
        if self.max_players >= 3:
            self._maybe_probe_second_player(frame_bgr, timestamp_ms, now_perf, is_bgr=True)
        return PendingRelayJob(
            future=fut,
            frame_bgr=frame_bgr,
            frame_left=frame_left,
            sample_bgr=frame_bgr,
            primary_eye=primary_eye,
            w=w,
            h=h,
            roi_box=None,
            dt_infer=dt_infer,
            now_perf=now_perf,
            capture_ts=capture_ts,
            t_infer_start=t_infer_start,
            is_acquiring_empty_room=False,
            duo_crops=True,
        )

    def _reset_crop_lanes(self) -> None:
        """After a missed crop: the next 4 frames take the full picture and every stage box starts over."""
        self._parallel_2p_miss_cooldown = 4
        self._slot_stage_rois = [None] * 4
        self._slot_roi_oversize = [0] * 4

    def _remap_crop_pairs(self, pairs: Any) -> List[RawPoseDetection]:
        """
        Maps `(detection, crop box)` pairs (detection not None) back to full-frame RawPoseDetections. Two crops that
        found the same person (dancers coming close: the crop of one shows the other too) give one of them.
        """
        out: List[RawPoseDetection] = []
        centres: List[Any] = []
        for det, box in pairs:
            r_nlm, r_seg = self._remap_crop_detection(det.norm_landmarks, det.segmentation_mask, box)
            c = self._shoulder_centre(r_nlm)
            if c is not None and any(self._same_spot(c, k) for k in centres):
                continue
            if c is not None:
                centres.append(c)
            out.append(RawPoseDetection(world_landmarks=det.world_landmarks, norm_landmarks=r_nlm, segmentation_mask=r_seg))
        return out

    def _remap_duo_crops(self, crop_out: Any) -> List[RawPoseDetection]:
        """Maps a pipelined 2P job's crop results back to the frame; a missed crop sends the next frames full-frame."""
        found = self._remap_crop_pairs([(det, box) for det, box in (crop_out or []) if det is not None])
        if len(found) < 2:
            self._reset_crop_lanes()
        return found

    def _seed_crop_plan(self) -> Optional[Tuple[List[Tuple[float, float, float, float]], List[int]]]:
        """
        While the probe's newcomer seeds the candidates: one crop per tracked dancer plus one per newcomer
        not standing on any of them, each on its own slot landmarker. The full-picture search the path
        took before cannot see dancers far from the camera (MediaPipe found nobody under ~40% of a
        1280x800 frame's height), so it lost the newcomer and the dancers already followed with it.
        None when there is nothing left to seed or a body is too large for a crop (then the full
        picture sees it anyway).
        """
        if (
            self._squad_seed_frames <= 0
            or not self._squad_seed
            or not backend_takes_bgr_crops(self.backend)
            or not backend_has_crops(self.backend)
            or not self._crops_ready()
        ):
            return None
        tracked = self._tracked_slot_indices()
        centres = []
        boxes: List[Tuple[float, float, float, float]] = []
        indices: List[int] = []
        for idx in tracked:
            lms = self.slots[idx].last_norm_landmarks
            sc = self._shoulder_centre(lms)
            if sc is None or len(lms) < 25:
                return None
            box, _ov = self._compute_hysteresis_stage_box(lms, None, 0)
            if box is None:
                return None
            centres.append(sc[0])
            boxes.append(box)
            indices.append(idx)
        empty = [i for i in range(self.max_players) if i not in tracked]
        added = 0
        for det in self._squad_seed:
            sc = self._shoulder_centre(getattr(det, "norm_landmarks", None))
            if sc is None or added >= len(empty) or any(abs(sc[0] - c) < self.NEWCOMER_GAP_MIN for c in centres):
                continue
            box, _ov = self._compute_hysteresis_stage_box(det.norm_landmarks, None, 0)
            if box is None:
                return None
            centres.append(sc[0])
            boxes.append(box)
            indices.append(empty[added])
            added += 1
        if added == 0:
            self._squad_seed_frames = 0  # every newcomer is followed now
            return None
        # A crop with two people finds one of them twice: each ends a little past halfway to the next person
        m = self.DUO_SPLIT_MARGIN
        boxes = [
            (
                max([b[0]] + [0.5 * (c + o) - m for o in centres if o < c]), b[1],
                min([b[2]] + [0.5 * (c + o) + m for o in centres if o > c]), b[3],
            )
            for b, c in zip(boxes, centres, strict=True)
        ]
        return boxes, indices


__all__ = [
    "PendingRelayJob",
    "TrackerCropSchedulerMixin",
    "_RemappedLandmark",
    "_RemappedSegMask",
]
