"""
Small Space Assist: completes the body that the image border cuts off when dancing 1.1-1.6 m from the camera.

Works on the raw landmarks, before calibration, so calibration, estimator, silhouette and preview all see the
same body. Landmarks that the camera really sees are never changed.
"""
import math
from typing import Any, List, Optional, Tuple

from .landmarks import (
    LEFT_ANKLE, LEFT_ELBOW, LEFT_FOOT_INDEX, LEFT_HIP, LEFT_INDEX, LEFT_KNEE, LEFT_PINKY, LEFT_SHOULDER,
    LEFT_THUMB, LEFT_WRIST, NOSE, RIGHT_ANKLE, RIGHT_ELBOW, RIGHT_FOOT_INDEX, RIGHT_HIP, RIGHT_INDEX,
    RIGHT_KNEE, RIGHT_PINKY, RIGHT_SHOULDER, RIGHT_THUMB, RIGHT_WRIST,
)

Vec = Tuple[float, float, float]

_ARMS = (
    ("left", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, (LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)),
    ("right", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, (RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB)),
)
_LEGS = (
    ("left", LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, (29, LEFT_FOOT_INDEX)),
    ("right", RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, (30, RIGHT_FOOT_INDEX)),
)
_FIT_POINTS = (NOSE, 7, 8, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_HIP, RIGHT_HIP)


class _Landmark:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x: float, y: float, z: float, visibility: float):
        self.x, self.y, self.z = x, y, z
        self.visibility = visibility
        self.presence = 1.0


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _along(a: Vec, u: Vec, k: float) -> Vec:
    return (a[0] + u[0] * k, a[1] + u[1] * k, a[2] + u[2] * k)


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v: Vec) -> Optional[Vec]:
    n = math.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-5 else None


def _conf(lm: Any) -> float:
    c = min(float(getattr(lm, "visibility", 1.0)), float(getattr(lm, "presence", 1.0)))
    return c if math.isfinite(c) and math.isfinite(lm.x) and math.isfinite(lm.y) else 0.0


def _carry(v: Vec, old: Vec, new: Vec) -> Vec:
    """Applies to `v` the shortest rotation that takes the unit vector `old` to `new`."""
    c = _dot(old, new)
    if c < -0.95:
        return new
    ax = (old[1] * new[2] - old[2] * new[1], old[2] * new[0] - old[0] * new[2], old[0] * new[1] - old[1] * new[0])
    cr = (ax[1] * v[2] - ax[2] * v[1], ax[2] * v[0] - ax[0] * v[2], ax[0] * v[1] - ax[1] * v[0])
    k = _dot(ax, v) / (1.0 + c)
    return (v[0] * c + cr[0] + ax[0] * k, v[1] * c + cr[1] + ax[1] * k, v[2] * c + cr[2] + ax[2] * k)


class SmallSpaceAssist:
    """Per-player state of the Small Space Assist mode."""

    EDGE = 0.03                 # image border band where a landmark is already being cut
    BOTTOM = 0.965              # an ankle or knee below this line is cut by the bottom border
    SEEN_CONF = 0.50
    REACH_CONF = 0.50           # wrist completed from a visible elbow
    FAR_REACH_CONF = 0.42       # whole arm out of frame: direction comes from memory
    LEG_CONF = 0.40             # tracked by the game, but never used for calibration or floor height
    LEG_LOST_S = 0.25
    LEG_BACK_S = 0.50
    FULL_BODY_S = 1.50          # both legs seen for this long before the full-body height may be used
    FAR_SCALE, NEAR_SCALE = 0.55, 0.85   # frame heights per metre at about 2.0 m and 1.3 m
    NEAR_DEPTH_GAIN = 0.58
    NOTICE_HOLD_S = 0.6

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.closeness = 0.0            # 0 = normal distance, 1 = about 1.3 m or less
        self.hips_seen = False
        self.legs_trusted = False       # both legs seen long enough to measure the full height
        self.completed_arms: Tuple[str, ...] = ()
        self.notice = ""                # "", "reach" or "edge": what the preview should tell the player
        self._notice_s = 0.0
        self._scale: Optional[float] = None
        self._len = {"upper_arm": 0.27, "forearm": 0.24, "torso": 0.48, "hip_half": 0.10}
        self._arm_mem = {}
        self._leg_cut = {"left": True, "right": True}
        self._leg_clock = {"left": 0.0, "right": 0.0}
        self._knee_seen = {"left": False, "right": False}
        self._legs_s = 0.0

    def depth_gain(self, gain: float) -> float:
        """Monocular depth gain: up close, perspective exaggerates whatever points at the camera."""
        return gain + self.closeness * (min(gain, self.NEAR_DEPTH_GAIN) - gain)

    def complete(
        self, world_lm: Any, norm_lm: Any, aspect: float, dt: Optional[float],
        body_cache: Any = None, scale: float = 1.0, drop_m: float = 0.0,
    ) -> Tuple[Any, Any]:
        """
        Returns (world, normalized) landmarks with the cut limbs completed. `scale` is the calibrator scale and
        `drop_m` how far the hips are below the standing pose, both in game metres.
        """
        if world_lm is None or norm_lm is None or min(len(world_lm), len(norm_lm)) < 33:
            return world_lm, norm_lm
        dt = min(0.10, max(0.004, float(dt))) if dt else 1.0 / 30.0
        scale = max(0.75, min(1.50, float(scale or 1.0)))
        conf = [_conf(lm) for lm in norm_lm]
        if min(conf[LEFT_SHOULDER], conf[RIGHT_SHOULDER]) < 0.25:
            self._update_notice("", dt)
            return world_lm, norm_lm
        pos: List[Vec] = [(float(p.x), float(p.y), float(p.z)) for p in world_lm]
        self._update_scale(pos, norm_lm, conf, aspect, dt)
        if self._scale is None:
            return world_lm, norm_lm

        world, norm = list(world_lm), list(norm_lm)

        def put(idx: int, p: Vec, anchor: int, c: float) -> None:
            """Places a landmark in both spaces; the image position is measured from a landmark already placed."""
            a = pos[anchor]
            pos[idx] = p
            world[idx] = _Landmark(p[0], p[1], p[2], c)
            norm[idx] = _Landmark(
                float(norm[anchor].x) + (p[0] - a[0]) * self._scale / aspect,
                float(norm[anchor].y) + (p[1] - a[1]) * self._scale,
                float(norm_lm[idx].z), c,
            )

        self._learn(pos, norm_lm, conf, body_cache, scale)
        reach = [side for side, *ids in _ARMS if self._complete_arm(side, *ids, pos, norm, conf, aspect, put, body_cache, scale)]
        self.completed_arms = tuple(reach)
        self._complete_hips(pos, norm_lm, conf, put)
        self._complete_legs(pos, norm_lm, conf, put, body_cache, scale, max(0.0, drop_m) / scale, dt)

        notice = "reach" if reach else ""
        for j in (LEFT_SHOULDER, RIGHT_SHOULDER):
            if not 0.05 <= float(norm_lm[j].x) <= 0.95 or float(norm_lm[j].y) < 0.05:
                notice = "edge"
        self._update_notice(notice, dt)
        return world, norm

    # ------------------------------------------------------------------ image scale and body proportions

    def _update_scale(self, pos, norm_lm, conf, aspect: float, dt: float) -> None:
        """Image scale (frame heights per metre) that best maps the visible upper body onto the image."""
        pts = [
            (pos[j][0], pos[j][1], float(norm_lm[j].x) * aspect, float(norm_lm[j].y))
            for j in _FIT_POINTS if conf[j] >= 0.50 and self._inside(norm_lm[j], 0.01)
        ]
        if len(pts) < 3:
            return
        m = [sum(p[k] for p in pts) / len(pts) for k in range(4)]
        spread = sum((p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2 for p in pts)
        if spread < 0.01:
            return
        s = sum((p[0] - m[0]) * (p[2] - m[2]) + (p[1] - m[1]) * (p[3] - m[3]) for p in pts) / spread
        if not 0.15 <= s <= 2.5:
            return
        first = self._scale is None
        self._scale = s if first else self._scale + (1.0 - math.exp(-dt / 0.10)) * (s - self._scale)
        near = max(0.0, min(1.0, (self._scale - self.FAR_SCALE) / (self.NEAR_SCALE - self.FAR_SCALE)))
        self.closeness += (1.0 if first else 1.0 - math.exp(-dt / 0.60)) * (near - self.closeness)

    def _learn(self, pos, norm_lm, conf, body_cache, scale: float) -> None:
        """Keeps this player's own lengths (raw world units) while the limbs are visible."""
        def observe(name: str, length: float, lo: float, hi: float) -> None:
            if lo <= length <= hi:
                self._len[name] += 0.05 * (length - self._len[name])

        for _, sh, el, wr, _ in _ARMS:
            if min(conf[sh], conf[el], conf[wr]) >= 0.72 and all(self._inside(norm_lm[j], 0.04) for j in (sh, el, wr)):
                observe("upper_arm", math.dist(pos[sh], pos[el]), 0.18, 0.40)
                observe("forearm", math.dist(pos[el], pos[wr]), 0.16, 0.36)
        if min(conf[LEFT_HIP], conf[RIGHT_HIP]) >= 0.72 and max(norm_lm[LEFT_HIP].y, norm_lm[RIGHT_HIP].y) < 0.95:
            sh_c, hip_c = self._mid(pos, LEFT_SHOULDER, RIGHT_SHOULDER), self._mid(pos, LEFT_HIP, RIGHT_HIP)
            observe("torso", math.dist(sh_c, hip_c), 0.34, 0.66)
            observe("hip_half", 0.5 * math.dist(pos[LEFT_HIP], pos[RIGHT_HIP]), 0.06, 0.18)

    def _bone(self, name: str, body_cache, scale: float) -> float:
        learned = body_cache.get_bone_length(name) if body_cache is not None else None
        return learned / scale if learned is not None else self._len[name]

    @staticmethod
    def _mid(pos, a: int, b: int) -> Vec:
        return tuple(0.5 * (pos[a][k] + pos[b][k]) for k in range(3))

    @staticmethod
    def _inside(lm: Any, margin: float) -> bool:
        return margin <= float(lm.x) <= 1.0 - margin and margin <= float(lm.y) <= 1.0 - margin

    # ------------------------------------------------------------------ arms

    def _complete_arm(self, side, sh, el, wr, fingers, pos, norm, conf, aspect, put, body_cache, scale) -> bool:
        shoulder_line = _unit(_sub(pos[LEFT_SHOULDER], pos[RIGHT_SHOULDER]))
        elbow_seen = conf[el] >= self.SEEN_CONF and self._inside(norm[el], 0.0)
        wrist_seen = conf[wr] >= self.SEEN_CONF and self._inside(norm[wr], self.EDGE)
        up = _unit(_sub(pos[el], pos[sh]))
        fore = _unit(_sub(pos[wr], pos[el]))
        if elbow_seen and wrist_seen:
            if up and fore and shoulder_line:
                self._arm_mem[side] = (up, fore, shoulder_line)
            return False
        if up is None or shoulder_line is None or wrist_seen or conf[sh] < self.SEEN_CONF:
            return False

        s = self._scale
        mem = self._arm_mem.get(side)
        if mem is not None and _dot(mem[2], shoulder_line) < 0.77:
            mem = None   # turned since the arm was last seen

        def leaves(at: Tuple[float, float], u: Vec, length: float) -> bool:
            x, y = at[0] + u[0] * length * s / aspect, at[1] + u[1] * length * s
            return not (self.EDGE <= x <= 1.0 - self.EDGE and self.EDGE <= y <= 1.0 - self.EDGE)

        l_up, l_fore = self._bone("upper_arm", body_cache, scale), self._bone("forearm", body_cache, scale)
        c = self.REACH_CONF
        elbow, at = pos[el], (float(norm[el].x), float(norm[el].y))
        if not elbow_seen:
            # Shoulder and elbow: believe the network only if it also says the elbow is out of the image
            c = self.FAR_REACH_CONF
            at_sh = (float(norm[sh].x), float(norm[sh].y))
            plausible = not self._inside(norm[el], 0.0) and 0.7 * l_up <= math.dist(pos[sh], pos[el]) <= 1.4 * l_up
            if not plausible:
                if mem is None or not leaves(at_sh, mem[0], l_up):
                    return False   # hidden inside the image: the estimator handles occlusion
                up = mem[0]
            elbow = _along(pos[sh], up, l_up)
            at = (at_sh[0] + up[0] * l_up * s / aspect, at_sh[1] + up[1] * l_up * s)

        if not leaves(at, up, l_fore) and (mem is None or not leaves(at, _carry(mem[1], mem[0], up), l_fore)):
            return False           # the arm cannot reach the border: the wrist is occluded, not cut
        raw_out = not self._inside(norm[wr], self.EDGE)
        if raw_out and fore and 0.7 * l_fore <= math.dist(pos[el], pos[wr]) <= 1.4 * l_fore:
            guess = fore
        else:
            guess = _carry(mem[1], mem[0], up) if mem is not None else up
        # If the wrist were inside the image it would be seen: open the elbow until it is not
        u = guess
        for k in range(1, 9):
            if leaves(at, u, l_fore):
                break
            t = k / 8.0
            u = _unit(tuple(guess[i] * (1.0 - t) + up[i] * t for i in range(3))) or up

        if not elbow_seen:
            put(el, elbow, sh, c)
        wrist = _along(elbow, u, l_fore)
        put(wr, wrist, el, c)
        flat = math.hypot(u[0], u[1])
        side_u = (-u[1] / flat, u[0] / flat, 0.0) if flat > 0.1 else (1.0, 0.0, 0.0)
        for finger, spread in zip(fingers, (0.025, -0.025, 0.035), strict=True):
            put(finger, _along(_along(wrist, u, 0.085), side_u, spread), wr, c)
        self._arm_mem[side] = (up, u, shoulder_line)
        return True

    # ------------------------------------------------------------------ hips and legs

    def _complete_hips(self, pos, norm_lm, conf, put) -> None:
        c = min(conf[LEFT_HIP], conf[RIGHT_HIP])
        y = max(float(norm_lm[LEFT_HIP].y), float(norm_lm[RIGHT_HIP].y))
        if self.hips_seen:
            self.hips_seen = c >= 0.25 and y <= 1.0
        else:
            self.hips_seen = c >= 0.45 and y <= self.BOTTOM
        if self.hips_seen:
            return
        sh_c = self._mid(pos, LEFT_SHOULDER, RIGHT_SHOULDER)
        line = _sub(pos[LEFT_SHOULDER], pos[RIGHT_SHOULDER])
        line = _unit((line[0], 0.0, line[2])) or (1.0, 0.0, 0.0)
        centre = (sh_c[0], sh_c[1] + self._len["torso"], sh_c[2])
        hip_conf = max(0.48, 0.85 * min(conf[LEFT_SHOULDER], conf[RIGHT_SHOULDER]))
        # Measured from the near shoulder; the width difference is horizontal and small
        put(LEFT_HIP, _along(centre, line, self._len["hip_half"]), LEFT_SHOULDER, hip_conf)
        put(RIGHT_HIP, _along(centre, line, -self._len["hip_half"]), RIGHT_SHOULDER, hip_conf)

    def _complete_legs(self, pos, norm_lm, conf, put, body_cache, scale: float, drop: float, dt: float) -> None:
        thigh, calf = (
            body_cache.get_leg_lengths(self._len["torso"], scale=scale)
            if body_cache is not None else (self._len["torso"] * 1.05, self._len["torso"])
        )
        line = _sub(pos[LEFT_SHOULDER], pos[RIGHT_SHOULDER])
        fwd = _unit((line[2], 0.0, -line[0])) or (0.0, 0.0, -1.0)
        for side, hip, knee, ankle, (heel, toe) in _LEGS:
            good = conf[ankle] >= 0.55 and float(norm_lm[ankle].y) <= 0.94 and self.hips_seen
            cut = max(float(norm_lm[ankle].y), float(norm_lm[knee].y)) > self.BOTTOM or not self.hips_seen
            lost = conf[ankle] < 0.30
            self._leg_clock[side] = self._leg_clock[side] + dt if (good if self._leg_cut[side] else lost) else 0.0
            if self._leg_cut[side]:
                self._leg_cut[side] = self._leg_clock[side] < self.LEG_BACK_S
            else:
                self._leg_cut[side] = cut or self._leg_clock[side] >= self.LEG_LOST_S
            if not self._leg_cut[side]:
                continue

            # Feet stay where the standing legs reach: the knees absorb a squat instead of going through the floor
            total = thigh + calf
            reach = max(0.35 * total, min(0.995 * total, total - drop))
            foot = (pos[hip][0], pos[hip][1] + reach, pos[hip][2])
            limit, need = (0.95, 0.45) if self._knee_seen[side] else (0.92, 0.65)
            self._knee_seen[side] = self.hips_seen and conf[knee] >= need and float(norm_lm[knee].y) <= limit
            if self._knee_seen[side]:
                down = _unit(_sub((pos[knee][0], foot[1], foot[2]), pos[knee])) or (0.0, 1.0, 0.0)
                if down[1] < 0.3:
                    down = (0.0, 1.0, 0.0)
                foot = _along(pos[knee], down, calf)
            else:
                a = (thigh * thigh - calf * calf + reach * reach) / (2.0 * reach)
                bend = math.sqrt(max(0.0, thigh * thigh - a * a))
                put(knee, _along((pos[hip][0], pos[hip][1] + a, pos[hip][2]), fwd, bend), hip, self.LEG_CONF)
            put(ankle, foot, knee, self.LEG_CONF)
            put(heel, _along((foot[0], foot[1] + 0.04, foot[2]), fwd, -0.04), ankle, self.LEG_CONF)
            put(toe, _along((foot[0], foot[1] + 0.05, foot[2]), fwd, 0.12), ankle, self.LEG_CONF)
        self._legs_s = 0.0 if any(self._leg_cut.values()) else self._legs_s + dt
        self.legs_trusted = self._legs_s >= self.FULL_BODY_S

    def _update_notice(self, notice: str, dt: float) -> None:
        if notice:
            self.notice, self._notice_s = notice, self.NOTICE_HOLD_S
        else:
            self._notice_s -= dt
            if self._notice_s <= 0.0:
                self.notice = ""


__all__ = ["SmallSpaceAssist"]
