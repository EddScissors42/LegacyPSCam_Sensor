"""
Skalitz Tracking Engine — Second-Player Probe, Static Ghost Memory & Idle Room Mode.

Mixin extracted from `skalitz/engine/tracker.py` (100% backend-agnostic, zero mediapipe/Qt/Win32).
Handles asynchronous newcomer probing (painting followed dancers grey so a 1-pose probe spots
additional dancers), static ghost memory (so inanimate objects read as people stop triggering 2P),
and low-CPU empty-room idle detection cadence.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from skalitz.engine.game_slots import _landmark_height, _partial_pose_inside
from skalitz.kinematics.landmarks import LEFT_SHOULDER, LEFT_WRIST, RIGHT_SHOULDER, RIGHT_WRIST
from skalitz.logging_bridge import log_event, log_throttled


class TrackerProbeAndIdleMixin:
    """
    Newcomer probe, static-ghost suppression, and empty-room idle mode for SkalitzTracker.

    The annotations below are annotations only (no class attributes): SkalitzTracker.__init__ sets each of
    them, and tests/test_refactor_characterization.py checks that it does.
    """

    # Host contract (SkalitzTracker.__init__)
    cfg: Dict[str, Any]
    max_players: int
    slots: List[Any]
    backend: Any
    _path_counts: Dict[str, int]
    # Host methods this mixin calls
    _PROBE_HOST_METHODS = (
        "_shoulder_centre",             # TrackerGameSlotsMixin
    )

    # Owned state (initialized in SkalitzTracker.__init__)
    _duo_hold_until: float
    _solo_block_reason: str
    _squad_seed: List[Any]
    _squad_seed_frames: int
    _static_ghosts: List[List[Any]]
    _solo_probe_future: Any
    _solo_probe_next_ts: float
    _probe_last_run: float
    _probe_thumb: Optional[np.ndarray]
    _probe_streak: int
    _probe_hit_ts: float
    _room_empty_since: Optional[float]
    _idle_last_run: float
    _idle_thumb: Optional[np.ndarray]
    idle_active: bool
    _idle_decided_frame: Any
    _idle_decided_skip: bool
    _idle_decided_at: float

    # 2P, one dancer in view: how often the second-player probe runs, and how long the full 2P path
    # stays on after the probe sees someone (or after the second dancer was last tracked)
    SOLO_2P_PROBE_INTERVAL_S = 0.30
    SOLO_2P_JOIN_HOLD_S = 3.0
    # 3P/4P with 2+ dancers in view: the probe (the followed dancers painted grey) is what finds a newcomer;
    # its detection is added to the next SQUAD_SEED_FRAMES frames' candidates so the newcomer is acquired.
    SQUAD_SEED_FRAMES = 8
    SOLO_2P_LEAVE_HOLD_S = 1.5
    # A slot counts as a dancer in view only with a real detection this recent (not coasting, not a
    # held identity lock): one dancer re-found in slot 2 while slot 1 still holds them is still one dancer
    SOLO_2P_FRESH_S = 0.30
    # Probes that must see the second dancer, at most SOLO_2P_PROBE_WITHIN_S apart (not in a row: with several
    # people in the picture, or a dancer with an arm over their face, every other probe misses)
    SOLO_2P_PROBE_CONFIRM = 2
    SOLO_2P_PROBE_WITHIN_S = 1.0
    SOLO_2P_MIN_HEIGHT_RATIO = 0.60    # second dancer's height vs the tallest body seen
    NEWCOMER_GAP_WIDTHS = 1.5          # shoulder widths from a followed dancer (see _newcomer_gap)
    NEWCOMER_GAP_MIN = 0.12            # and share of the picture, at least and at most
    NEWCOMER_GAP_MAX = 0.20
    # A pose that was tracked, never moved, never joined the game and was lost marks its place as a still
    # ghost (an object the network reads as a person). For STATIC_GHOST_S the probe ignores a pose standing
    # there (within STATIC_GHOST_REACH shoulder widths, similar size) unless its wrists moved by
    # STATIC_GHOST_MOVE shoulder widths since the last probe saw it.
    STATIC_GHOST_S = 180.0
    STATIC_GHOST_REACH = 1.0
    STATIC_GHOST_MOVE = 0.35
    # The probe hides the followed dancer and runs num_poses=1 on the rest of the picture, and only
    # when something moved there since the last probe, or at least every SOLO_2P_PROBE_FORCE_S.
    SOLO_2P_PROBE_FORCE_S = 2.0
    SOLO_2P_PROBE_THUMB_W = 64
    SOLO_2P_PROBE_MOTION_LEVEL = 18     # grey levels a thumbnail pixel must change by
    SOLO_2P_PROBE_MOTION_FRAC = 0.004   # share of the thumbnail outside the dancer that must change
    SOLO_2P_PROBE_MAX_HIDE = 0.70       # never hide more than this share of the width
    # Idle (empty, still room): IDLE_AFTER_S after the last tracked dancer, and while the picture does not
    # change, the full-picture search runs IDLE_DETECT_HZ times a second instead of on every frame.
    IDLE_AFTER_S = 6.0
    IDLE_DETECT_HZ = 4.0

    def _solo_2p_relay_allowed(self) -> bool:
        """
        2P+: True while only one dancer is tracked, so that frame can take the fast 1-pose relay path.
        Also collects the probe: with one dancer it looks for a second, in 3P/4P with two for a third.
        """
        if not bool(self.cfg.get("solo_relay_2p_enabled", True)) or len(self.slots) < 2:
            return False
        now = time.perf_counter()
        n_fresh = sum(self._slot_freshly_detected(s) for s in self.slots[: self.max_players])
        self._collect_probe(now, n_fresh)
        if n_fresh >= 2:
            self._duo_hold_until = now + self.SOLO_2P_LEAVE_HOLD_S
            self._solo_block_reason = "two dancers detected"
            return False
        return now >= self._duo_hold_until

    def _collect_probe(self, now: float, n_fresh: int) -> None:
        """
        Reads a finished probe. Two hits at most SOLO_2P_PROBE_WITHIN_S apart confirm a newcomer, and the last one seeds
        the next frames' candidates (`_squad_seed`). With one dancer in view the next frames also take the
        full 2P path (`_duo_hold_until`).
        """
        fut = self._solo_probe_future
        if fut is None or not fut.done():
            return
        self._solo_probe_future = None
        if n_fresh >= 2 and self.max_players < 3:
            # 2P with both dancers in view: nobody left to look for. Dropped, not kept: read once a dancer
            # leaves, its old detection would confirm a "newcomer" where they stood and seed it again. The
            # streak goes too: a hit from before both were tracked must not let one later hit confirm.
            self._probe_streak = 0
            return
        try:
            dets = fut.result()
        except Exception:
            dets = []
        newcomers = self._probe_newcomers(dets)
        if now - self._probe_hit_ts > self.SOLO_2P_PROBE_WITHIN_S:
            self._probe_streak = 0
        if not newcomers:
            return
        self._probe_hit_ts = now
        self._probe_streak += 1
        if self._probe_streak < self.SOLO_2P_PROBE_CONFIRM:
            return
        self._probe_streak = 0
        self._path_counts["probe_hits"] += 1
        if n_fresh >= 2:
            self._squad_seed = newcomers
            self._squad_seed_frames = self.SQUAD_SEED_FRAMES
            self._solo_block_reason = "probe saw another dancer"
            log_throttled(
                "squad_join", "INFO", "TRACKING_4P",
                "Another dancer seen beside the others: adding them (up to 4).",
                interval_s=10.0,
            )
        else:
            self._seed_second_dancer(now, newcomers, "probe saw a second dancer")

    def _seed_second_dancer(self, now: float, newcomers: List[Any], reason: str) -> None:
        """One dancer followed and another one confirmed: the next frames take the full 2P path and look there."""
        self._duo_hold_until = now + self.SOLO_2P_JOIN_HOLD_S
        self._squad_seed = newcomers
        self._squad_seed_frames = self.SQUAD_SEED_FRAMES
        self._solo_block_reason = reason
        log_throttled(
            "solo_2p_join", "INFO", "TRACKING_2P",
            "Second dancer seen: switching from the 1-dancer relay to the full 2P path.",
            interval_s=10.0,
        )

    def _take_squad_seed(self, result: Any) -> Any:
        """Adds the probe's newcomer to this frame's candidates unless one already stands there."""
        if self._squad_seed_frames <= 0 or not self._squad_seed:
            return result
        self._squad_seed_frames -= 1
        if len(self._tracked_slot_indices()) >= self.max_players:
            self._squad_seed_frames = 0
            return result
        out = list(result or [])
        have = []
        for det in out:
            lms = getattr(det, "norm_landmarks", None)
            if lms is not None and len(lms) > max(LEFT_SHOULDER, RIGHT_SHOULDER):
                have.append(0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x)))
        if not have and self._tracked_slot_indices():
            return result   # alone in the frame, the newcomer would be taken for the followed dancer
        for det in self._squad_seed:
            lms = det.norm_landmarks
            cx = 0.5 * (float(lms[LEFT_SHOULDER].x) + float(lms[RIGHT_SHOULDER].x))
            if all(abs(cx - x) >= 0.15 for x in have):
                out.append(det)
        return out

    def _tracked_slot_indices(self) -> List[int]:
        """Indices of the slots with a dancer currently tracked."""
        return [i for i, s in enumerate(getattr(self, "slots", [])[: self.max_players]) if s.is_currently_tracked]

    def _slot_freshly_detected(self, slot: Any) -> bool:
        if getattr(slot, "last_norm_landmarks", None) is None:
            return False
        return float(getattr(slot, "_dt_since_detection", 0.0) or 0.0) < self.SOLO_2P_FRESH_S

    def _idle_skip_search(self, frame_bgr: Any, now_perf: float) -> bool:
        """
        True when this frame's full-picture search can be skipped: nobody tracked for IDLE_AFTER_S, the
        64 px thumbnail has not changed since the last search, the last search was less than
        1 / IDLE_DETECT_HZ ago and no pose is waiting for its entry confirmation. The frame is then
        finished as an empty room without calling MediaPipe.
        """
        t_now = time.perf_counter()
        if frame_bgr is not None and frame_bgr is self._idle_decided_frame and t_now - self._idle_decided_at < 0.004:
            return self._idle_decided_skip   # the relay path decided for this frame a moment ago
        skip = self._idle_decide(frame_bgr, now_perf)
        self._idle_decided_frame, self._idle_decided_skip, self._idle_decided_at = frame_bgr, skip, t_now
        return skip

    def _idle_decide(self, frame_bgr: Any, now_perf: float) -> bool:
        if not bool(self.cfg.get("idle_mode_enabled", True)):
            self.idle_active = False
            return False
        if any(s.is_currently_tracked for s in self.slots[: self.max_players]):
            self._room_empty_since = None
            self._idle_thumb = None
            self.idle_active = False
            return False
        if self._room_empty_since is None:
            self._room_empty_since = now_perf
        if now_perf - self._room_empty_since < float(self.cfg.get("idle_after_s", self.IDLE_AFTER_S)):
            self.idle_active = False
            return False
        self.idle_active = True
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
            return False
        ih, iw = frame_bgr.shape[:2]
        tw = self.SOLO_2P_PROBE_THUMB_W
        th = max(8, int(round(ih * tw / float(max(1, iw)))))
        thumb = cv2.cvtColor(cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev = self._idle_thumb
        hz = max(0.1, float(self.cfg.get("idle_detect_hz", self.IDLE_DETECT_HZ)))
        due = (now_perf - self._idle_last_run) >= 1.0 / hz
        moved = (
            prev is None
            or prev.shape != thumb.shape
            or int(np.count_nonzero(cv2.absdiff(thumb, prev) > self.SOLO_2P_PROBE_MOTION_LEVEL))
            >= self.SOLO_2P_PROBE_MOTION_FRAC * thumb.size
        )
        # A pose the last search found waits for its entry confirmation (consecutive frames): a skipped
        # search counts as a miss and restarts it, so someone who walked in and stood still was never taken.
        confirming = any(getattr(s, "_entry_confirm_streak", 0) > 0 for s in self.slots[: self.max_players])
        if due or moved or confirming:
            # The reference is the picture at the last search, so a slow walk-in adds up until it counts
            self._idle_thumb = thumb
            self._idle_last_run = now_perf
            self._path_counts["idle_runs"] += 1
            return False
        self._path_counts["idle_skips"] += 1
        return True

    def _maybe_probe_second_player(
        self, rgb: np.ndarray, timestamp_ms: int, now_perf: float, *, is_bgr: bool = False
    ) -> None:
        """
        Every SOLO_2P_PROBE_INTERVAL_S, looks for a second dancer next to the one followed:
          - nobody followed: no probe, the relay frame itself is already searching the whole picture;
          - the followed dancer's column of the picture is painted grey and a num_poses=1 probe runs on
            the copy, so whoever it finds is someone else (about half the cost of num_poses=2);
          - it runs only if a 64 px thumbnail outside that column changed since the last probe, while a
            hit is waiting for its confirmation, or at least every SOLO_2P_PROBE_FORCE_S.
        """
        probe = getattr(self.backend, "submit_second_player_probe", None)
        if probe is None or self._solo_probe_future is not None or now_perf < self._solo_probe_next_ts:
            return
        self._solo_probe_next_ts = now_perf + self.SOLO_2P_PROBE_INTERVAL_S
        known_all = [self.slots[i].last_norm_landmarks for i in self._tracked_slot_indices()]
        known_all = [k for k in known_all if k is not None]
        if not known_all or rgb is None or getattr(rgb, "ndim", 0) != 3:
            self._probe_thumb = None
            return
        ih, iw = rgb.shape[:2]
        bands = [bd for bd in (self._probe_hide_band(k) for k in known_all) if bd is not None]

        tw = self.SOLO_2P_PROBE_THUMB_W
        th = max(8, int(round(ih * tw / float(max(1, iw)))))
        to_gray = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        thumb = cv2.cvtColor(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA), to_gray)
        hidden = np.zeros(tw, dtype=bool)
        for bd in bands:
            hidden[int(bd[0] * tw): int(np.ceil(bd[1] * tw))] = True
        thumb[:, hidden] = 0
        prev = self._probe_thumb
        self._probe_thumb = thumb
        forced = self._probe_streak > 0 or (now_perf - self._probe_last_run) >= self.SOLO_2P_PROBE_FORCE_S
        if not forced and prev is not None and prev.shape == thumb.shape:
            outside = th * int(np.count_nonzero(~hidden))
            changed = int(np.count_nonzero(cv2.absdiff(thumb, prev) > self.SOLO_2P_PROBE_MOTION_LEVEL))
            if changed < self.SOLO_2P_PROBE_MOTION_FRAC * max(1, outside):
                self._path_counts["probe_skips"] += 1
                return
        img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) if is_bgr else np.ascontiguousarray(rgb).copy()
        for bd in bands:
            img[:, int(bd[0] * iw): int(np.ceil(bd[1] * iw))] = 114
        try:
            self._solo_probe_future = probe(img, int(timestamp_ms))
        except Exception:
            self._solo_probe_future = None
        if self._solo_probe_future is not None:
            self._probe_last_run = now_perf
            self._path_counts["probe_runs"] += 1

    def _probe_hide_band(self, lms: Any) -> Optional[Tuple[float, float]]:
        """Horizontal span `(x0, x1)` (0-1) covering the followed dancer, or None when too wide to hide."""
        xs = [
            float(lm.x) for lm in lms
            if min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0))) >= 0.30
        ]
        if len(xs) < 6:
            return None
        lo, hi = max(0.0, min(xs)), min(1.0, max(xs))
        pad = max(0.04, 0.15 * (hi - lo))
        lo, hi = max(0.0, lo - pad), min(1.0, hi + pad)
        if hi - lo > self.SOLO_2P_PROBE_MAX_HIDE:
            return None
        return lo, hi

    def _probe_sees_second_dancer(self, dets: Any) -> bool:
        return bool(self._probe_newcomers(dets))

    def _remember_static_ghost(self, now: float, pos: Tuple[float, float, float]) -> None:
        ghosts = getattr(self, "_static_ghosts", [])
        ghosts = [g for g in ghosts if now - g[0] <= self.STATIC_GHOST_S]
        for g in ghosts:
            if math.hypot(pos[0] - g[1], pos[1] - g[2]) <= self.STATIC_GHOST_REACH * max(pos[2], g[3], 0.03):
                g[0], g[1], g[2], g[3] = now, pos[0], pos[1], pos[2]
                break
        else:
            ghosts.append([now, pos[0], pos[1], pos[2], None])
            log_event(
                "INFO", "TRACKING_2P",
                f"A still pose that never danced was lost at x={pos[0]:.2f}: the probe ignores it there now.",
            )
        self._static_ghosts = ghosts

    def _is_static_ghost(self, lms: Any, now: float) -> bool:
        """True for a probe pose standing still where a still ghost was (its wrists did not move since)."""
        c = self._shoulder_centre(lms)
        if c is None or c[2] < 1e-3:
            return False
        ghosts = [g for g in getattr(self, "_static_ghosts", []) if now - g[0] <= self.STATIC_GHOST_S]
        self._static_ghosts = ghosts
        for g in ghosts:
            gw = max(g[3], 0.03)
            if math.hypot(c[0] - g[1], c[1] - g[2]) > self.STATIC_GHOST_REACH * max(c[2], gw):
                continue
            if not 0.7 <= c[2] / gw <= 1.4:
                continue
            wrists = []
            for wi in (LEFT_WRIST, RIGHT_WRIST):
                wl = lms[wi] if len(lms) > wi else None
                wrists.append(None if wl is None else ((float(wl.x) - c[0]) / c[2], (float(wl.y) - c[1]) / c[2]))
            moved = 0.0
            if g[4] is not None:
                for w0, w1 in zip(g[4], wrists, strict=True):
                    if w0 is not None and w1 is not None:
                        moved = max(moved, math.hypot(w1[0] - w0[0], w1[1] - w0[1]))
            g[4] = wrists
            if moved >= self.STATIC_GHOST_MOVE:
                return False   # a person moving there now
            g[0] = now
            return True
        return False

    def _probe_newcomers(self, dets: Any) -> List[Any]:
        """The probe's detections standing apart from every dancer already followed (by shoulder centre).

        A candidate must also be person-sized: at least SOLO_2P_MIN_HEIGHT_RATIO of the tallest body
        in the probe or of the dancer already followed, so small partial detections do not count.
        """
        known_all = [self.slots[i].last_norm_landmarks for i in self._tracked_slot_indices()]
        known_all = [k for k in known_all if k is not None and len(k) > max(LEFT_SHOULDER, RIGHT_SHOULDER)]
        known = known_all[0] if known_all else None
        cands: List[Tuple[float, float, Any]] = []
        for det in dets or []:
            lms = getattr(det, "norm_landmarks", None)
            if lms is None or len(lms) <= max(LEFT_SHOULDER, RIGHT_SHOULDER):
                continue
            ls, rs = lms[LEFT_SHOULDER], lms[RIGHT_SHOULDER]
            if min(float(getattr(ls, "visibility", 1.0)), float(getattr(rs, "visibility", 1.0))) < 0.5:
                continue
            if any(_partial_pose_inside(lms, k) for k in known_all):
                continue   # a second pose on part of the dancer already followed (seated, on the floor)
            if self._is_static_ghost(lms, time.perf_counter()):
                continue   # an object that was already read as a still person here
            cands.append((self._shoulder_centre(lms), _landmark_height(lms), det))
        ref_h = max([h for _, h, _d in cands] + [_landmark_height(k) for k in known_all] + [0.0])
        min_h = self.SOLO_2P_MIN_HEIGHT_RATIO * ref_h
        sized = [(c, d) for c, h, d in cands if h >= min_h]
        if len(known_all) <= 1 and len(sized) >= 2 and abs(sized[0][0][0] - sized[1][0][0]) >= self.NEWCOMER_GAP_MIN:
            return [d for _c, d in sized]
        if sized and known is not None:
            kc = [self._shoulder_centre(k) for k in known_all]
            return [d for c, d in sized if all(abs(c[0] - k[0]) >= self._newcomer_gap(c[2], k[2]) for k in kc)]
        return []

    def _newcomer_gap(self, width_a: float, width_b: float) -> float:
        """How far apart (share of the picture) two shoulder centres are two people: by their size, so dancers far
        from the camera can stand side by side."""
        return min(
            self.NEWCOMER_GAP_MAX, max(self.NEWCOMER_GAP_MIN, self.NEWCOMER_GAP_WIDTHS * max(width_a, width_b))
        )


__all__ = ["TrackerProbeAndIdleMixin"]
