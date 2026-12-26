"""
Energy scale: shrinks how far the shoulders, elbows, hips and knees swing around their recent average.

The game's energy (camera scoring, Just Sweat meter) comes from those eight articulations (`motion_EnergyFactor_*`
in Legacy Lab.exe). With `energy_scale` < 1 each limb bone's direction is pulled toward its average direction of
the last AVERAGE_TAU_S, so the articulation angles move `scale` times as much and the energy drops with them,
while bone lengths and the dancer's place stay. 1.0 (the default) leaves the skeleton untouched.

The scale depends on how fast each limb moves (`adaptive_energy_scale`): a phone-in-hand session showed the camera
inflating slow, light moves about 2x while fast, strong moves came out about right, so `energy_scale` is the scale
of slow moves (hand or ankle below V_SLOW relative to its shoulder or hip) and moves above V_FAST keep only
FAST_KEEP of that reduction.

Caveat: the camera scoring takes Perfect away below an energy factor of 0.4 (JD2022 `scoringcameraparams`), so
weak moves may lose Perfects below 1.0.

`PhoneEnergyCalibrator` suggests a value: with a phone held in one hand (Phone Controller paired), it compares the
phone's measured acceleration with the acceleration of the hand the camera tracks and reports how much bigger the
tracked motion is.
"""
from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

Joint = Tuple[float, float, float, float]

# (parent, child, joints carried with the child), root first
_CHAINS = (
    ((4, 5, (6, 7, 21, 22)), (5, 6, (7, 21, 22)), (6, 7, (21, 22))),
    ((8, 9, (10, 11, 23, 24)), (9, 10, (11, 23, 24)), (10, 11, (23, 24))),
    ((12, 13, (14, 15)), (13, 14, (15,)), (14, 15, ())),
    ((16, 17, (18, 19)), (17, 18, (19,)), (18, 19, ())),
)
_BONES = [b for chain in _CHAINS for b in chain]
_BONE_CHAIN = [ci for ci, chain in enumerate(_CHAINS) for _ in chain]
# (root, end) whose relative speed tells how fast each chain moves: shoulder→hand, hip→ankle
_CHAIN_SPEED = ((4, 7), (8, 11), (12, 14), (16, 18))

# Measured with a phone in hand at energy_scale 0.40 (2026-12-26): the scale that made the camera hand match the
# phone was ~0.5 below 0.7 m/s of hand speed (relative to the shoulder), ~0.6 at 1.2-1.5 m/s, ~0.8 above 1.8 m/s
V_SLOW = 0.6     # m/s: at or below, the full `energy_scale`
V_FAST = 2.0     # m/s: at or above, only FAST_KEEP of the reduction
FAST_KEEP = 0.4


def adaptive_energy_scale(speed: float, slow_scale: float) -> float:
    """Scale for a limb moving at `speed` m/s: `slow_scale` when slow, easing to 1 - (1 - slow_scale)·FAST_KEEP."""
    s = min(1.0, max(0.0, float(slow_scale)))
    s_fast = 1.0 - (1.0 - s) * FAST_KEEP
    t = min(1.0, max(0.0, (float(speed) - V_SLOW) / (V_FAST - V_SLOW)))
    return s + (s_fast - s) * t * t * (3.0 - 2.0 * t)


def _slerp_unit(u0: np.ndarray, u1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit 3D vectors."""
    dot = max(-1.0, min(1.0, float(np.dot(u0, u1))))
    if dot > 0.999999:
        return u1
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    if sin_t < 1e-6:
        out = u0 + t * (u1 - u0)
        n = float(np.linalg.norm(out))
        return out / n if n > 1e-6 else u1
    out = (math.sin((1.0 - t) * theta) * u0 + math.sin(t * theta) * u1) / sin_t
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-6 else u1


class LimbEnergyScaler:
    AVERAGE_TAU_S = 0.8
    SPEED_TAU_S = 0.3       # smoothing of each chain's speed, so the scale glides instead of pumping

    def __init__(self) -> None:
        self._mean: Optional[np.ndarray] = None       # average direction per bone
        self._prev_dir: Optional[np.ndarray] = None   # last published unit direction per bone (angular deadzone)
        self._prev_rel: Optional[np.ndarray] = None   # end-minus-root per chain on the last frame
        self.chain_speed = np.zeros(len(_CHAINS))     # smoothed m/s per chain (input skeleton)

    def reset(self) -> None:
        self._mean = None
        self._prev_dir = None
        self._prev_rel = None
        self.chain_speed = np.zeros(len(_CHAINS))

    def apply(
        self,
        joints: Sequence[Joint],
        dt: float,
        scale: float,
        z_scale: Optional[float] = None,
        deadzone_rad: float = 0.0,
    ) -> List[Joint]:
        """
        Applies optional limb-swing shaping on the 8 energy articulations while preserving exact bone lengths
        and torso position:
          - `scale` (0.30..1.00): scales XY (and Z when `z_scale` is None) swing around the recent 0.8 s mean.
          - `z_scale` (0.30..1.00, optional): additional selective depth-axis (Z) swing multiplier so excess
            monocular/stereo Z energy can be trimmed without reducing XY amplitude or hurting Perfect scoring.
          - `deadzone_rad` (>= 0): C1-smooth per-bone angular deadzone on frame-to-frame direction steps
            (`step / deadzone_rad` below threshold, 100% pass-through above) to suppress resting/calm angular
            tremor without shrinking real dance moves.
        """
        s_xy = max(0.0, float(scale))
        s_z_rel = 1.0 if z_scale is None else max(0.0, float(z_scale))
        dz = max(0.0, float(deadzone_rad))
        if (s_xy >= 0.999 and s_z_rel >= 0.999 and dz <= 1e-6) or len(joints) < 25:
            self.reset()
            return list(joints)
        p = np.array([j[:3] for j in joints], dtype=np.float64)
        rel = np.array([p[e] - p[r] for r, e in _CHAIN_SPEED])
        if self._prev_rel is not None and dt > 1e-4:
            raw = np.minimum(np.linalg.norm(rel - self._prev_rel, axis=1) / dt, 8.0)
            k = 1.0 - math.exp(-dt / self.SPEED_TAU_S)
            self.chain_speed += k * (raw - self.chain_speed)
        self._prev_rel = rel
        dirs = np.zeros((len(_BONES), 3))
        lengths = np.zeros(len(_BONES))
        for k, (a, b, _) in enumerate(_BONES):
            d = p[b] - p[a]
            lengths[k] = float(np.linalg.norm(d))
            dirs[k] = d / lengths[k] if lengths[k] > 1e-6 else 0.0
        if self._mean is None:
            self._mean = dirs.copy()
            self._prev_dir = dirs.copy()
            return list(joints)
        alpha = 1.0 - math.exp(-max(0.0, dt) / self.AVERAGE_TAU_S)
        self._mean += alpha * (dirs - self._mean)
        norms = np.linalg.norm(self._mean, axis=1, keepdims=True)
        self._mean = np.where(norms > 1e-6, self._mean / np.maximum(norms, 1e-6), dirs)
        if self._prev_dir is None:
            self._prev_dir = dirs.copy()
        chain_scale = [adaptive_energy_scale(v, s_xy) for v in self.chain_speed]
        out = p.copy()
        for k, (a, b, carried) in enumerate(_BONES):
            if lengths[k] <= 1e-6:
                continue
            s_c = chain_scale[_BONE_CHAIN[k]]
            axis_scale = np.array([s_c, s_c, s_c * s_z_rel], dtype=np.float64)
            want = self._mean[k] + axis_scale * (dirs[k] - self._mean[k])
            n = float(np.linalg.norm(want))
            if n < 1e-6:
                continue
            u_want = want / n
            if dz > 1e-6:
                u_prev = self._prev_dir[k]
                pn = float(np.linalg.norm(u_prev))
                if pn > 1e-6:
                    u_prev_n = u_prev / pn
                    dot = max(-1.0, min(1.0, float(np.dot(u_prev_n, u_want))))
                    step_ang = math.acos(dot)
                    if step_ang < dz:
                        u_want = _slerp_unit(u_prev_n, u_want, step_ang / dz)
            self._prev_dir[k] = u_want
            target = out[a] + u_want * lengths[k]
            shift = target - out[b]
            out[b] = target
            for c in carried:
                out[c] += shift
        return [(float(q[0]), float(q[1]), float(q[2]), float(j[3])) for q, j in zip(out, joints, strict=True)]



class LimbAngleTremorFilter:
    """
    Speed-adaptive low-pass on the direction of each arm and leg bone, which steadies the articulation angles.

    Legacy Lab reads energy from the angles of shoulders, elbows, hips and knees. Its own log (2026-12-26) showed
    calm workout parts scored about as intense as intense ones, and the elbow angle sent to the game carried 6-12°
    of frame-to-frame wobble (38-46 % of its whole path, much of it along depth), which counts as energy. Each
    bone direction is filtered One Euro style: cutoff MIN_CUTOFF_HZ while the bone turns slowly, opening by
    BETA_HZ_PER_RADPS with its turning speed, with depth at DEPTH_CUTOFF_SCALE of that. The chain is rebuilt from the
    root with the measured bone lengths, so the dancer's place, torso and limb lengths stay. Config key
    `limb_angle_filter_enabled` (default off: in a Just Sweat A/B it lowered calm and intense moves alike, ~12%, so it cost INTENSE drops without adding contrast).
    """

    # Replaying that session: about -20 % elbow path on calm parts, -12 % on intense ones, ~1 frame of lag. Lower or
    # fixed cutoffs cut more but take as much from intense moves (whose curve already sat below its 1.0 targets).
    MIN_CUTOFF_HZ = 3.0
    BETA_HZ_PER_RADPS = 0.3
    MAX_CUTOFF_HZ = 14.0
    DEPTH_CUTOFF_SCALE = 0.6
    SPEED_CUTOFF_HZ = 1.5
    MAX_GAP_S = 0.25

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._dir: Optional[np.ndarray] = None                 # filtered unit direction per bone
        self._vel = np.zeros((len(_BONES), 3))                 # low-passed direction change per second
        self.cutoff_hz = np.full(len(_BONES), self.MIN_CUTOFF_HZ)

    @staticmethod
    def _alpha(cutoff_hz, dt: float):
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * np.asarray(cutoff_hz) * dt))

    def apply(self, joints: Sequence[Joint], dt: float) -> List[Joint]:
        if len(joints) < 25:
            self.reset()
            return list(joints)
        p = np.array([j[:3] for j in joints], dtype=np.float64)
        dirs = np.zeros((len(_BONES), 3))
        lengths = np.zeros(len(_BONES))
        for k, (a, b, _) in enumerate(_BONES):
            d = p[b] - p[a]
            lengths[k] = float(np.linalg.norm(d))
            dirs[k] = d / lengths[k] if lengths[k] > 1e-6 else 0.0
        if self._dir is None or not (1e-4 < dt <= self.MAX_GAP_S) or not np.all(np.isfinite(dirs)):
            self._dir = dirs
            self._vel[:] = 0.0
            return list(joints)
        # turning speed from the low-passed change vector: wobble averages out there, a real swing does not
        self._vel += self._alpha(self.SPEED_CUTOFF_HZ, dt) * ((dirs - self._dir) / dt - self._vel)
        speed = np.minimum(np.linalg.norm(self._vel, axis=1), 30.0)
        fc = np.minimum(self.MAX_CUTOFF_HZ, self.MIN_CUTOFF_HZ + self.BETA_HZ_PER_RADPS * speed)
        self.cutoff_hz = fc
        a_xy = self._alpha(fc, dt)
        a_z = self._alpha(fc * self.DEPTH_CUTOFF_SCALE, dt)
        alpha = np.stack([a_xy, a_xy, a_z], axis=1)
        new = self._dir + alpha * (dirs - self._dir)
        n = np.linalg.norm(new, axis=1, keepdims=True)
        self._dir = np.where(n > 1e-6, new / np.maximum(n, 1e-6), dirs)
        out = p.copy()
        for k, (a, b, carried) in enumerate(_BONES):
            if lengths[k] <= 1e-6:
                continue
            target = out[a] + self._dir[k] * lengths[k]
            shift = target - out[b]
            out[b] = target
            for c in carried:
                out[c] += shift
        return [(float(q[0]), float(q[1]), float(q[2]), float(j[3])) for q, j in zip(out, joints, strict=True)]

class RootSwayFilter:
    """
    Speed-adaptive low-pass (One-Euro) on the whole body's position, carried by SpineBase: the skeleton is shifted
    rigidly, so the pose itself is untouched.

    Legacy Lab's camera energy is the mass-weighted acceleration of 20 joints, and the hips, knees and feet carry
    much of the mass. A replay of a 2026-12-26 Just Sweat workout through a replica of that formula showed the
    body's slow sway and wobble inflating the lightest moves most: with this filter the lightest 10 % of moves lose
    ~23 % of their energy, the median ~6 % and the strongest ~0 %, for ~2.4 cm of mean root offset.
    Fast travel (steps, jumps) raises the cutoff and passes through. Config key `root_sway_filter_enabled`.
    """

    MIN_CUTOFF_HZ = 1.0
    BETA_HZ_PER_MPS = 2.0
    SPEED_CUTOFF_HZ = 1.0
    MAX_GAP_S = 0.25

    def __init__(self) -> None:
        self._root: Optional[np.ndarray] = None
        self._raw: Optional[np.ndarray] = None
        self._vel = np.zeros(3)

    def reset(self) -> None:
        self._root = None
        self._raw = None
        self._vel = np.zeros(3)

    @staticmethod
    def _alpha(cutoff_hz: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff_hz * dt))

    def apply(self, joints: Sequence[Joint], dt: float) -> List[Joint]:
        if len(joints) < 25:
            self.reset()
            return list(joints)
        raw = np.array(joints[0][:3], dtype=np.float64)
        if self._root is None or self._raw is None or not (0.0 < float(dt) <= self.MAX_GAP_S):
            self._root = raw.copy()
            self._raw = raw.copy()
            self._vel = np.zeros(3)
            return list(joints)
        dt = float(dt)
        self._vel += self._alpha(self.SPEED_CUTOFF_HZ, dt) * ((raw - self._raw) / dt - self._vel)
        self._raw = raw
        cutoff = self.MIN_CUTOFF_HZ + self.BETA_HZ_PER_MPS * float(np.linalg.norm(self._vel))
        self._root += self._alpha(cutoff, dt) * (raw - self._root)
        sx, sy, sz = (float(c) for c in (self._root - raw))
        return [(float(j[0]) + sx, float(j[1]) + sy, float(j[2]) + sz, float(j[3])) for j in joints]


_G = 9.80665
_HANDS = (("left", 7), ("right", 11))


def _gauss_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    if x.ndim == 1:
        return np.convolve(pad, k, mode="valid")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], axis=1)


class PhoneEnergyCalibrator:
    """
    Compares a hand-held phone's accelerometer with the tracked hand to suggest `energy_scale`.

    Both sides are reduced to the same rotation-free signal: |acceleration including gravity| - g, which is the
    phone's own reading (its orientation does not change the magnitude) and, for the camera, |g·up + hand
    acceleration| - g. Every UPDATE_S the last WINDOW_S are resampled at GRID_HZ, smoothed alike, aligned by the
    best lag (the phone arrives before the camera frame) and checked on both hands: the hand that matches the phone
    best gives the window's ratio phone RMS / camera RMS. Windows where the phone barely moves or the shapes do not
    match are skipped. Each window also records the hand's speed relative to its shoulder, so the scale it was
    played at (`adaptive_energy_scale`) and the scale that would have matched the phone are known; the suggestion
    is the `energy_scale` whose curve fits those targets best, clamped to 0.30-1.00.
    """

    WINDOW_S = 6.0
    UPDATE_S = 2.0
    GRID_HZ = 30.0
    SMOOTH_SIGMA = 1.5          # grid samples (~50 ms): keeps dance motion, drops sensor/landmark noise
    MAX_LAG_S = 0.35
    CAMERA_DELAY_S = 0.4        # newest part of the window skipped: the camera frame lags the phone packet
    MIN_PHONE_RMS = 1.0         # m/s²: below that the dancer is close to still
    MIN_CORR = 0.5
    MIN_WINDOWS = 3
    MAX_WINDOWS = 30
    MAX_GAP_S = 0.25

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._phone: Deque[Tuple[float, float, float, float]] = deque(maxlen=4000)
            self._body: Deque[Tuple[float, np.ndarray]] = deque(maxlen=1200)
            self._ratios: Deque[float] = deque(maxlen=self.MAX_WINDOWS)
            self._hands: Deque[str] = deque(maxlen=self.MAX_WINDOWS)
            self._targets: Deque[Tuple[float, float]] = deque(maxlen=self.MAX_WINDOWS)   # (input speed, scale)
            self._last_update = 0.0
            self._last: Dict[str, Any] = {}
            self._windows_seen = 0

    def feed_phone(self, t: float, accel_g: Sequence[float]) -> None:
        with self._lock:
            self._phone.append((float(t), float(accel_g[0]) * _G, float(accel_g[1]) * _G, float(accel_g[2]) * _G))

    def feed_body(self, t: float, joints: Optional[Sequence[Sequence[float]]], tracked: bool = True) -> None:
        if not tracked or not joints or len(joints) < 12:
            return
        hands = np.array([[float(c) for c in joints[i][:3]] for _, i in _HANDS]
                         + [[float(c) for c in joints[i][:3]] for i in (4, 8)], dtype=np.float64)
        with self._lock:
            self._body.append((float(t), hands))

    def update(self, now: float, current_scale: float = 1.0) -> Optional[Dict[str, Any]]:
        """Runs one comparison every UPDATE_S; returns the new status then, otherwise None."""
        if now - self._last_update < self.UPDATE_S:
            return None
        self._last_update = now
        with self._lock:
            phone = list(self._phone)
            body = list(self._body)
        result = self._compare(phone, body, now)
        self._windows_seen += 1
        if result is not None:
            self._ratios.append(result["ratio"])
            self._hands.append(result["hand"])
            self._last = result
            # the scale this window was played at, from the hand speed before scaling (output speed / scale)
            v_out = float(result.get("hand_speed", 0.0))
            s_eff = adaptive_energy_scale(v_out, current_scale)
            for _ in range(4):
                s_eff = adaptive_energy_scale(v_out / max(s_eff, 0.05), current_scale)
            v_in = v_out / max(s_eff, 0.05)
            self._targets.append((v_in, s_eff * result["ratio"]))
        return self.status(current_scale)

    def status(self, current_scale: float = 1.0) -> Dict[str, Any]:
        n = len(self._ratios)
        out: Dict[str, Any] = {"windows": n, "windows_seen": self._windows_seen, "ready": n >= self.MIN_WINDOWS}
        if n:
            ratio = float(np.median(np.array(self._ratios)))
            out.update(ratio=ratio, hand=max(set(self._hands), key=list(self._hands).count),
                       suggested=self._fit_slow_scale(float(current_scale) * ratio),
                       corr=self._last.get("corr", 0.0), phone_rms=self._last.get("phone_rms", 0.0),
                       camera_rms=self._last.get("camera_rms", 0.0))
        return out

    def _fit_slow_scale(self, fallback: float) -> float:
        """The energy_scale whose speed curve best matches the per-window target scales (least squares)."""
        if not self._targets:
            return round(min(1.0, max(0.30, fallback)), 2)
        v = np.array([t[0] for t in self._targets])
        target = np.clip(np.array([t[1] for t in self._targets]), 0.0, 1.5)
        grid = np.arange(0.30, 1.0001, 0.01)
        err = [float(np.sum((np.array([adaptive_energy_scale(x, g) for x in v]) - target) ** 2)) for g in grid]
        return round(float(grid[int(np.argmin(err))]), 2)

    def _compare(self, phone, body, now: float) -> Optional[Dict[str, Any]]:
        t1 = now - self.CAMERA_DELAY_S
        t0 = t1 - self.WINDOW_S
        if len(phone) < 20 or len(body) < 20:
            return None
        pt = np.array([p[0] for p in phone])
        pa = np.array([p[1:] for p in phone])
        bt = np.array([b[0] for b in body])
        bh = np.stack([b[1] for b in body])
        lag_n = int(round(self.MAX_LAG_S * self.GRID_HZ))
        dt = 1.0 / self.GRID_HZ
        grid = np.arange(t0 - lag_n * dt, t1 + lag_n * dt + 1e-9, dt)
        for times in (pt, bt):
            inside = times[(times >= grid[0] - dt) & (times <= grid[-1] + dt)]
            if (len(inside) < 2 or inside[0] > grid[0] + self.MAX_GAP_S or inside[-1] < grid[-1] - self.MAX_GAP_S
                    or float(np.max(np.diff(inside))) > self.MAX_GAP_S):
                return None
        # the phone turns slowly next to SMOOTH_SIGMA, so smoothing its vector matches smoothing the hand's position
        vec_p = _gauss_smooth(np.stack([np.interp(grid, pt, pa[:, c]) for c in range(3)], axis=1), self.SMOOTH_SIGMA)
        sig_p = np.linalg.norm(vec_p, axis=1)
        gravity_free = float(np.median(sig_p)) < 0.5 * _G    # some browsers only give acceleration without gravity
        sig_p = sig_p - (0.0 if gravity_free else _G)
        core = slice(lag_n, len(grid) - lag_n)
        best: Optional[Dict[str, Any]] = None
        for name, h in ((n, k) for k, (n, _) in enumerate(_HANDS)):
            pos = np.stack([np.interp(grid, bt, bh[:, h, c]) for c in range(3)], axis=1)
            pos = _gauss_smooth(pos, self.SMOOTH_SIGMA)
            acc = np.zeros_like(pos)
            acc[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) / (dt * dt)
            acc[0], acc[-1] = acc[1], acc[-2]
            c, c_rms = self._camera_signal(acc[core], 1.0, gravity_free)
            if c_rms < 1e-6:
                continue
            for lag in range(-lag_n, lag_n + 1):
                seg = sig_p[lag_n + lag: len(grid) - lag_n + lag]
                p = seg - seg.mean()
                p_rms = float(np.sqrt(np.mean(p * p)))
                if p_rms < 1e-6:
                    continue
                corr = float(np.mean(p * c) / (p_rms * c_rms))
                if best is None or corr > best["corr"]:
                    best = {"hand": name, "lag_s": lag * dt, "corr": corr, "phone_rms": p_rms, "camera_rms": c_rms,
                            "_acc": acc[core], "_h": h}
        if best is None or best["phone_rms"] < self.MIN_PHONE_RMS or best["corr"] < self.MIN_CORR:
            return None
        # |g + k·a| - g is not linear in k: find the gain k that gives the camera signal the phone's RMS
        acc = best.pop("_acc")
        h = best.pop("_h")
        if bh.shape[1] >= 4:
            rel = np.stack([np.interp(grid, bt, bh[:, h, c] - bh[:, 2 + h, c]) for c in range(3)], axis=1)
            rel = _gauss_smooth(rel, self.SMOOTH_SIGMA)
            best["hand_speed"] = float(np.mean(np.linalg.norm(np.diff(rel[core], axis=0), axis=1)) / dt)
        lo, hi = 0.05, 4.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if self._camera_signal(acc, mid, gravity_free)[1] < best["phone_rms"]:
                lo = mid
            else:
                hi = mid
        best["ratio"] = 0.5 * (lo + hi)
        return best

    @staticmethod
    def _camera_signal(acc: np.ndarray, gain: float, gravity_free: bool) -> Tuple[np.ndarray, float]:
        a = acc * gain
        if gravity_free:
            sig = np.linalg.norm(a, axis=1)
        else:
            sig = np.linalg.norm(a + np.array([0.0, _G, 0.0]), axis=1) - _G
        sig = sig - sig.mean()
        return sig, float(np.sqrt(np.mean(sig * sig)))


__all__ = ["LimbAngleTremorFilter", "LimbEnergyScaler", "PhoneEnergyCalibrator", "RootSwayFilter", "adaptive_energy_scale"]
