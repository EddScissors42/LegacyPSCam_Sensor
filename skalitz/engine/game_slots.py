"""
Skalitz Tracking Engine — Game Admission, Duplicate-Slot Release & Stable Game Slots.

Mixin extracted from `skalitz/engine/tracker.py` (100% backend-agnostic, zero mediapipe/Qt/Win32).
Keeps each active player pinned to one Kinect v2 game slot (`TrackingId = 1001 + slot`) across
engine slot handovers, filters out bystanders/viewers until they dance, and releases secondary
MediaPipe duplicate poses (including smaller partial poses fitted on folded legs on the floor).
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace as dc_replace
import math
from typing import Any, Dict, List, Optional, Tuple

from skalitz.kinematics.landmarks import (
    LEFT_ANKLE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from skalitz.logging_bridge import log_throttled


def _landmark_height(lms: Any) -> float:
    """Vertical span of a pose's landmarks in normalised image units (0 when empty)."""
    if not lms:
        return 0.0
    ys = [float(p.y) for p in lms]
    return max(ys) - min(ys)


def _landmark_box(lms: Any, min_vis: float = 0.3) -> Optional[Tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) of a pose's landmarks seen with at least `min_vis` (all of them if too few are)."""
    if not lms:
        return None
    pts = [p for p in lms if float(getattr(p, "visibility", 1.0)) >= min_vis]
    if len(pts) < 6:
        pts = list(lms)
    xs = [float(p.x) for p in pts]
    ys = [float(p.y) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


# A pose this much inside another's box, and this much shorter, is a second pose on the same body
PARTIAL_POSE_INSIDE = 0.80
PARTIAL_POSE_HEIGHT = 0.80


def _partial_pose_inside(small: Any, big: Any) -> bool:
    """
    True when pose `small` lies inside pose `big` (PARTIAL_POSE_INSIDE of its box) and is clearly shorter.
    Seated or on the floor MediaPipe sometimes fits a second, smaller pose onto part of the dancer's body
    (the folded legs, say): its shoulders sit far from the dancer's, so the shoulder test misses it.
    """
    a, b = _landmark_box(small), _landmark_box(big)
    if a is None or b is None:
        return False
    ah, bh = a[3] - a[1], b[3] - b[1]
    area = max(1e-6, (a[2] - a[0]) * ah)
    if bh <= 1e-3 or ah > PARTIAL_POSE_HEIGHT * bh:
        return False
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / area >= PARTIAL_POSE_INSIDE


class TrackerGameSlotsMixin:
    """
    Game admission, duplicate-slot release, and stable Kinect v2 game-slot mapping for SkalitzTracker.

    The annotations below are annotations only (no class attributes): SkalitzTracker.__init__ sets each of
    them, and tests/test_refactor_characterization.py checks that it does. The methods here still read
    them through getattr with defaults, because tests build trackers with SkalitzTracker.__new__.
    """

    # Host methods this mixin calls
    _GAME_SLOTS_HOST_METHODS = (
        "_remember_static_ghost",       # TrackerProbeAndIdleMixin
    )

    # Owned state (initialized in SkalitzTracker.__init__)
    _admission: List[Dict[str, Any]]
    _admit_ghosts: List[Tuple[float, float, float, float, Optional[int]]]
    _game_slot_of: Dict[int, int]
    _game_hold: Dict[int, Tuple[float, Any]]
    _last_game_out: List[Any]
    _last_live_game_slots: set
    _dup_since: Dict[Tuple[int, int], float]

    # Game admission (2P-4P): the first dancer goes to the game at once; anyone joining while another is
    # in the game is tracked but kept out of it until they dance: ADMIT_MIN_S in view, wrists moving
    # ADMIT_ACTIVITY body units (relative to their own shoulders) over ADMIT_WINDOW_S, standing in place
    # (at most ADMIT_MAX_DRIFT body units over 1 s, so people walking past never qualify) and, on the
    # stereo PlayStation Camera, within ADMIT_MAX_DZ_M of a dancer already in the game. A dancer standing
    # still for OUT_STILL_S while another one dances leaves the game until they dance again: to stay in, wrist
    # and ankle motion together only need STAY_LEVEL (steps with the arms down, slow parts of a song count),
    # and frames where they are not seen (overlap coasting, a held lock) do not count as standing still.
    ADMIT_MIN_S = 1.5
    ADMIT_WINDOW_S = 3.0
    ADMIT_ACTIVITY = 3.2
    ACTIVITY_SMOOTH_S = 0.1
    ACTIVITY_SAMPLE_S = 0.4
    ACTIVITY_DEADBAND = 0.3
    ADMIT_MAX_DRIFT = 1.5
    ADMIT_MAX_DZ_M = 1.2
    ACTIVE_LEVEL = 3.0
    STAY_LEVEL = 1.5
    OUT_STILL_S = 15.0

    # A player lost from their slot and found again in another slot (or a second pose that sat on them
    # takes over) within this time and distance keeps their place in the game
    ADMIT_HANDOVER_S = 3.0
    ADMIT_HANDOVER_REACH = 0.12
    # A pose kept out of the game that sat on an in-game player this recently inherits their place when
    # they are lost, wherever they went meanwhile (crouching, jumping: the lost pose froze where it was)
    ADMIT_SHADOW_S = 1.0

    # Two slots on one person this long: the extra one is released (see _release_duplicate_slots)
    DUP_RELEASE_S = 0.3
    DUP_REACH = 0.6  # shoulder centres closer than this many shoulder widths are one person
    # Depth gap (m) above which a smaller pose inside another's box is a second person behind them
    DUP_PARTIAL_MAX_DZ_M = 0.5

    # A player lost from the game is still sent, frozen, for this long (rides through a short loss)
    GAME_HOLD_S = 0.8

    @staticmethod
    def _shoulder_centre(lms: Any) -> Optional[Tuple[float, float, float]]:
        if lms is None or len(lms) <= max(LEFT_SHOULDER, RIGHT_SHOULDER):
            return None
        ls, rs = lms[LEFT_SHOULDER], lms[RIGHT_SHOULDER]
        sh_w = math.hypot(float(rs.x) - float(ls.x), float(rs.y) - float(ls.y))
        return 0.5 * (float(ls.x) + float(rs.x)), 0.5 * (float(ls.y) + float(rs.y)), sh_w

    def _keep_newcomers_off_tracked(
        self, active_slots: List[Any], assignments: Dict[int, int], valid_dets: List[Any]
    ) -> Dict[int, int]:
        """
        3P/4P: a detection given to an empty slot while it stands on a tracked dancer who got nothing this
        frame goes to that dancer instead. Otherwise one person whose pose jitters (or who gets a second
        pose) ends up in two slots, and the extra slot keeps the path from going back to 1P/2P.
        """
        out = dict(assignments)
        for s_idx, d_idx in list(out.items()):
            if active_slots[s_idx].is_currently_tracked:
                continue
            c = self._shoulder_centre(valid_dets[d_idx][1])
            if c is None:
                continue
            for t_idx, slot in enumerate(active_slots):
                if t_idx == s_idx or t_idx in out or not slot.is_currently_tracked:
                    continue
                k = self._shoulder_centre(slot.last_norm_landmarks)
                if k is None:
                    continue
                reach = max(0.06, 0.6 * max(c[2], k[2]))
                if math.hypot(c[0] - k[0], c[1] - k[1]) < reach:
                    del out[s_idx]
                    out[t_idx] = d_idx
                    break
        return out

    @staticmethod
    def _new_admission() -> Dict[str, Any]:
        return {
            "in_game": False,
            "held": False,
            "since": None,
            "prev": None,
            "ema": None,
            "ema_t": None,
            "moves": deque(),
            "drift": deque(),
            "last_active": 0.0,
            "pos": None,
            "shadow_t": None,
            "legs": deque(),
            "legs_prev": None,
            "tick": None,
            "unseen_s": 0.0,
        }

    def _take_admission_handover(self, i: int, now: float) -> Optional[Tuple[Any, ...]]:
        """The place of an in-game player lost moments ago where slot `i` stands now (used up), or None."""
        pos = self._admission[i].get("pos")
        ghosts = [g for g in getattr(self, "_admit_ghosts", []) if now - g[0] <= self.ADMIT_HANDOVER_S]
        self._admit_ghosts = ghosts
        if pos is None:
            return None
        shadow_t = self._admission[i].get("shadow_t")
        if ghosts and shadow_t is not None and now - shadow_t <= self.ADMIT_SHADOW_S:
            ghosts.sort(key=lambda g: math.hypot(pos[0] - g[1], pos[1] - g[2]))
            return ghosts.pop(0)
        for g in ghosts:
            reach = max(self.ADMIT_HANDOVER_REACH, 1.5 * max(g[3], pos[2]))
            if math.hypot(pos[0] - g[1], pos[1] - g[2]) <= reach:
                ghosts.remove(g)
                return g
        return None

    def _admit_for_game(
        self, active_slots: List[Any], players_out: List[Any], now: float, stereo: bool
    ) -> List[Any]:
        """
        2P-4P: keeps out of the game (body, tracked bit and silhouette) any dancer not admitted yet, so a
        person watching, filming or walking past is never a player. Tracking itself is not touched.
        """
        adm = self._admission
        while len(adm) < len(active_slots):
            adm.append(self._new_admission())
        # Per-slot activity: wrist motion relative to the dancer's own shoulders, and how far the body drifts
        for i, slot in enumerate(active_slots):
            a = adm[i]
            pf = players_out[i] if i < len(players_out) else None
            if not slot.is_currently_tracked:
                if a["since"] is not None:
                    still_ghost = (
                        not a["in_game"] and a["last_active"] == 0.0 and a["pos"] is not None
                        and (a["shadow_t"] is None or now - a["shadow_t"] > self.ADMIT_SHADOW_S)
                    )
                    if still_ghost:
                        self._remember_static_ghost(now, a["pos"])
                    if a["in_game"] and a["pos"] is not None:
                        self._admit_ghosts = getattr(self, "_admit_ghosts", [])
                        self._admit_ghosts.append((now, *a["pos"], self._game_slots().pop(i, None)))
                    adm[i] = self._new_admission()
                continue
            if a["since"] is None:
                a["since"] = now
            lms = getattr(pf, "norm_landmarks", None) if pf is not None and pf.tracked and not pf.coasting else None
            c = self._shoulder_centre(lms) if lms is not None else None
            tick, a["tick"] = a.get("tick"), now
            if c is None or c[2] < 1e-3:
                # Not seen this frame (coasting, overlap, held lock): the standing-still clock waits
                if a["in_game"] and tick is not None:
                    a["unseen_s"] = a.get("unseen_s", 0.0) + (now - tick)
                continue
            sh_x, sh_y, sh_w = c
            a["pos"] = (sh_x, sh_y, sh_w)
            unit = max(sh_w, 0.25 * _landmark_height(lms), 1e-3)
            raw = []
            for wi in (LEFT_WRIST, RIGHT_WRIST):
                wl = lms[wi]
                ok = min(float(getattr(wl, "visibility", 1.0)), float(getattr(wl, "presence", 1.0))) >= 0.5
                raw.append(((float(wl.x) - sh_x) / unit, (float(wl.y) - sh_y) / unit) if ok else None)
            # Short smoothing of the wrist positions (time-based, so the same at 30 and 60 FPS)
            ema = a["ema"]
            k = 1.0 if ema is None else 1.0 - math.exp(-max(0.0, now - a["ema_t"]) / self.ACTIVITY_SMOOTH_S)
            rel = []
            for j, r in enumerate(raw):
                e = ema[j] if ema is not None else None
                if r is None:
                    rel.append(None)
                elif e is None:
                    rel.append(r)
                else:
                    rel.append((e[0] + k * (r[0] - e[0]), e[1] + k * (r[1] - e[1])))
            a["ema"], a["ema_t"] = rel, now
            legs = []
            for ai in (LEFT_ANKLE, RIGHT_ANKLE):
                al = lms[ai] if len(lms) > ai else None
                ok = al is not None and min(float(getattr(al, "visibility", 1.0)), float(getattr(al, "presence", 1.0))) >= 0.5
                legs.append(((float(al.x) - sh_x) / unit, (float(al.y) - sh_y) / unit) if ok else None)
            sh_w = unit
            prev = a["prev"]
            if prev is not None and now - prev[0] < self.ACTIVITY_SAMPLE_S:
                continue
            step = 0.0
            if prev is not None:
                for r0, r1 in zip(prev[1], rel, strict=True):
                    if r0 is not None and r1 is not None:
                        step += max(0.0, min(1.5, math.hypot(r1[0] - r0[0], r1[1] - r0[1])) - self.ACTIVITY_DEADBAND)
            a["prev"] = (now, rel)
            leg_step = 0.0
            if a.get("legs_prev") is not None:
                for r0, r1 in zip(a["legs_prev"], legs, strict=True):
                    if r0 is not None and r1 is not None:
                        leg_step += max(0.0, min(1.5, math.hypot(r1[0] - r0[0], r1[1] - r0[1])) - self.ACTIVITY_DEADBAND)
            a["legs_prev"] = legs
            a.setdefault("legs", deque()).append((now, leg_step))
            while a["legs"] and now - a["legs"][0][0] > self.ADMIT_WINDOW_S:
                a["legs"].popleft()
            a["moves"].append((now, step))
            a["drift"].append((now, sh_x / sh_w))
            while a["moves"] and now - a["moves"][0][0] > self.ADMIT_WINDOW_S:
                a["moves"].popleft()
            while a["drift"] and now - a["drift"][0][0] > 1.0:
                a["drift"].popleft()
            arms = sum(s for _, s in a["moves"])
            if arms >= self.ACTIVE_LEVEL or (a["in_game"] and arms + sum(s for _, s in a["legs"]) >= self.STAY_LEVEL):
                a["last_active"] = now
                a["unseen_s"] = 0.0

        def activity(i: int) -> float:
            return sum(s for _, s in adm[i]["moves"])

        def drift(i: int) -> float:
            d = adm[i]["drift"]
            return abs(d[-1][1] - d[0][1]) if len(d) >= 2 else 0.0

        tracked = [i for i, s in enumerate(active_slots) if s.is_currently_tracked]
        # Poses kept out of the game that sit on an in-game player (one person seen twice)
        for i in tracked:
            pos = adm[i]["pos"]
            if adm[i]["in_game"] or pos is None:
                continue
            for j in tracked:
                q = adm[j]["pos"]
                if j == i or not adm[j]["in_game"] or q is None:
                    continue
                reach = max(self.ADMIT_HANDOVER_REACH, 1.5 * max(q[2], pos[2]))
                if math.hypot(pos[0] - q[0], pos[1] - q[1]) <= reach:
                    adm[i]["shadow_t"] = now
                    break
        for i in tracked:
            a = adm[i]
            others = [j for j in tracked if j != i and adm[j]["in_game"]]
            if a["in_game"]:
                # Standing still while someone else dances: out of the game until they dance again
                dancing_others = [j for j in others if now - adm[j]["last_active"] < 2.0]
                quiet_s = now - max(a["last_active"], a["since"]) - a.get("unseen_s", 0.0)
                if dancing_others and quiet_s > self.OUT_STILL_S:
                    a["in_game"] = False
                    a["unseen_s"] = 0.0
                    a["held"] = True
                    a["since"] = now
                    a["moves"].clear()
                    log_throttled(
                        f"admit_out_{i}", "INFO", "TRACKING_MP",
                        f"P{i + 1} stood still while others danced: out of the game until they dance.",
                        interval_s=5.0,
                    )
                continue
            ghost = self._take_admission_handover(i, now)
            if ghost is not None:
                # The same person, lost from their slot and found in this one (or a second pose that sat on
                # them taking over): keeps playing, in the same game slot, instead of waiting to dance again
                game_slot = ghost[4] if len(ghost) > 4 else None
                if game_slot is not None and game_slot not in self._game_slots().values():
                    self._game_slots()[i] = game_slot
                a["in_game"] = True
                a["held"] = False
                a["since"] = now
                a["last_active"] = now
                continue
            if not others and not a["held"]:
                a["in_game"] = True   # the first dancer into an empty game plays at once
                a["last_active"] = now
                continue
            # Kept out once (watching, filming, walking past): they join only by dancing, even when alone
            a["held"] = True
            if now - a["since"] < self.ADMIT_MIN_S or activity(i) < self.ADMIT_ACTIVITY or drift(i) > self.ADMIT_MAX_DRIFT:
                continue
            if stereo:
                pf = players_out[i] if i < len(players_out) else None
                zs = [
                    float(players_out[j].center_z) for j in others
                    if j < len(players_out) and players_out[j] is not None and players_out[j].tracked
                ]
                if pf is not None and zs and min(abs(float(pf.center_z) - z) for z in zs) > self.ADMIT_MAX_DZ_M:
                    continue
            a["in_game"] = True
            a["last_active"] = now
            log_throttled(f"admit_in_{i}", "INFO", "TRACKING_MP", f"P{i + 1} is dancing: joins the game.", interval_s=5.0)

        out = list(players_out)
        for i, pf in enumerate(out):
            if pf is not None and pf.tracked and i < len(adm) and not adm[i]["in_game"]:
                out[i] = dc_replace(pf, tracked=False)
        return out

    def _game_slots(self) -> Dict[int, int]:
        if not hasattr(self, "_game_slot_of"):
            self._game_slot_of = {}
        return self._game_slot_of

    def _release_duplicate_slots(
        self, active_slots: List[Any], players_out: List[Any], now: float, stereo: bool = False
    ) -> List[Any]:
        """
        2P-4P: one person followed by two slots (MediaPipe put a second pose on them) for DUP_RELEASE_S
        frees one of them. It keeps the slot with the live pose; with two live poses, the one in the game,
        else the older one. A smaller pose lying inside the other (`_partial_pose_inside`, e.g. on the
        folded legs of a dancer on the floor) is the second pose too, and the whole body keeps the slot.
        The game-admission handover then keeps the person playing.
        """
        dup_since = getattr(self, "_dup_since", None)
        if dup_since is None:
            dup_since = self._dup_since = {}
        cents = {}
        for i, slot in enumerate(active_slots):
            pf = players_out[i] if i < len(players_out) else None
            if pf is None or not slot.is_currently_tracked:
                continue
            c = self._shoulder_centre(getattr(slot, "last_norm_landmarks", None))
            if c is not None and c[2] > 1e-3:
                cents[i] = c
        close = set()
        partial: Dict[Tuple[int, int], int] = {}   # pair -> the slot holding the smaller pose inside the other
        keys = sorted(cents)
        for a_i, i in enumerate(keys):
            for j in keys[a_i + 1:]:
                ci, cj = cents[i], cents[j]
                reach = max(0.06, self.DUP_REACH * max(ci[2], cj[2]))
                same = math.hypot(ci[0] - cj[0], ci[1] - cj[1]) < reach
                if not same:
                    lm_i = getattr(active_slots[i], "last_norm_landmarks", None)
                    lm_j = getattr(active_slots[j], "last_norm_landmarks", None)
                    inner = i if _partial_pose_inside(lm_i, lm_j) else j if _partial_pose_inside(lm_j, lm_i) else None
                    if inner is not None and stereo:
                        zi, zj = float(players_out[i].center_z), float(players_out[j].center_z)
                        if abs(zi - zj) > self.DUP_PARTIAL_MAX_DZ_M:
                            inner = None   # a second person standing behind (or in front of) this one
                    if inner is not None:
                        partial[(i, j)] = inner
                        same = True
                if same:
                    close.add((i, j))
                    dup_since.setdefault((i, j), now)
        for k in list(dup_since):
            if k not in close:
                del dup_since[k]
        out = list(players_out)
        released = set()
        adm = getattr(self, "_admission", [])
        for (i, j) in sorted(close):
            if i in released or j in released or now - dup_since[(i, j)] < self.DUP_RELEASE_S:
                continue
            live_i, live_j = not out[i].coasting, not out[j].coasting
            if not live_i and not live_j:
                continue
            if (i, j) in partial and live_i and live_j:
                loser = partial[(i, j)]
            elif live_i != live_j:
                loser = j if live_i else i
            else:
                in_i = bool(adm[i]["in_game"]) if i < len(adm) else False
                in_j = bool(adm[j]["in_game"]) if j < len(adm) else False
                if in_i != in_j:
                    loser = j if in_i else i
                else:
                    since_i = (adm[i]["since"] if i < len(adm) else None) or now
                    since_j = (adm[j]["since"] if j < len(adm) else None) or now
                    loser = j if since_i <= since_j else i
            winner = j if loser == i else i
            if loser < len(adm) and winner < len(adm) and adm[loser]["in_game"] and not adm[winner]["in_game"]:
                # The live copy takes the player's place and game slot at once (no wait, no gap in the game)
                w_adm = adm[winner]
                w_adm["in_game"], w_adm["held"], w_adm["since"], w_adm["last_active"] = True, False, now, now
                game_slots = self._game_slots()
                if loser in game_slots:
                    game_slots[winner] = game_slots.pop(loser)
                adm[loser] = self._new_admission()
            active_slots[loser].reset(reset_identity=True)
            out[loser] = None
            released.add(loser)
            del dup_since[(i, j)]
            log_throttled(
                f"dup_release_{loser}", "INFO", "TRACKING_MP",
                f"P{loser + 1} was a second pose on P{(j if loser == i else i) + 1}: slot released.",
                interval_s=5.0,
            )
        return out

    def _to_game_slots(
        self, active_slots: List[Any], players_out: List[Any], now: float
    ) -> Tuple[List[Any], Dict[int, int]]:
        """
        2P-4P: reorders the in-game players into game slots. A player keeps their game slot while the engine
        moves them between its own slots, since the game knows a body by its slot (TrackingId 1001 + slot):
        a new slot is a new body to the game, which drops the player. The first player into an empty game
        gets P1. A player just lost is held (frozen) in their slot for GAME_HOLD_S. Returns the game-ordered
        frames and the map game slot -> engine slot.
        """
        n = len(players_out)
        mapping = self._game_slots()
        hold = getattr(self, "_game_hold", None)
        if hold is None:
            hold = self._game_hold = {}
        last = getattr(self, "_last_game_out", None) or []
        in_game = [
            i for i, pf in enumerate(players_out)
            if pf is not None and pf.tracked and pf.kinect_joints is not None
        ]
        for e in list(mapping):
            if e not in in_game or mapping[e] >= n:
                mapping.pop(e)
        # Game slots that had a live player last frame and lost them (here or in the admission) are held
        for g in getattr(self, "_last_live_game_slots", set()):
            if g not in mapping.values() and g not in hold and g < len(last) and last[g] is not None:
                hold[g] = (now, last[g])
        for g in list(hold):
            if now - hold[g][0] > self.GAME_HOLD_S or g in mapping.values():
                del hold[g]
        reserved = {
            g[4] for g in getattr(self, "_admit_ghosts", [])
            if len(g) > 4 and g[4] is not None and now - g[0] <= self.ADMIT_HANDOVER_S
        }
        for e in in_game:
            if e in mapping:
                continue
            used = set(mapping.values())
            if not used:
                g = 0   # alone in the game: P1, like a Kinect
                hold.clear()
            else:
                free = [k for k in range(n) if k not in used and k not in hold and k not in reserved]
                free = free or [k for k in range(n) if k not in used]
                if not free:
                    continue
                g = free[0]
            hold.pop(g, None)
            mapping[e] = g
        game_out: List[Any] = [None] * n
        game_to_engine: Dict[int, int] = {}
        for e, g in mapping.items():
            pf = players_out[e]
            game_out[g] = pf if pf.slot_index == g else dc_replace(pf, slot_index=g)
            game_to_engine[g] = e
        for g, (_t, pf) in hold.items():
            if game_out[g] is None:
                game_out[g] = pf
        self._last_game_out = game_out
        self._last_live_game_slots = set(mapping.values())
        return game_out, game_to_engine


__all__ = [
    "PARTIAL_POSE_HEIGHT",
    "PARTIAL_POSE_INSIDE",
    "TrackerGameSlotsMixin",
    "_landmark_box",
    "_landmark_height",
    "_partial_pose_inside",
]
