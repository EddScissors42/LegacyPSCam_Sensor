"""
Energy scale: shrinks how far the shoulders, elbows, hips and knees swing around their recent average.

The game's energy (camera scoring, Just Sweat meter) comes from those eight articulations (`motion_EnergyFactor_*`
in Legacy Lab.exe). With `energy_scale` < 1 each limb bone's direction is pulled toward its average direction of
the last AVERAGE_TAU_S, so the articulation angles move `scale` times as much and the energy drops with them,
while bone lengths and the dancer's place stay. 1.0 (the default) leaves the skeleton untouched.

Caveat: the camera scoring takes Perfect away below an energy factor of 0.4 (JD2022 `scoringcameraparams`), so
weak moves may lose Perfects below 1.0.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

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


class LimbEnergyScaler:
    AVERAGE_TAU_S = 0.8

    def __init__(self) -> None:
        self._mean: Optional[np.ndarray] = None   # average direction per bone

    def reset(self) -> None:
        self._mean = None

    def apply(self, joints: Sequence[Joint], dt: float, scale: float) -> List[Joint]:
        if scale >= 0.999 or len(joints) < 25:
            self._mean = None
            return list(joints)
        p = np.array([j[:3] for j in joints], dtype=np.float64)
        dirs = np.zeros((len(_BONES), 3))
        lengths = np.zeros(len(_BONES))
        for k, (a, b, _) in enumerate(_BONES):
            d = p[b] - p[a]
            lengths[k] = float(np.linalg.norm(d))
            dirs[k] = d / lengths[k] if lengths[k] > 1e-6 else 0.0
        if self._mean is None:
            self._mean = dirs.copy()
            return list(joints)
        alpha = 1.0 - math.exp(-max(0.0, dt) / self.AVERAGE_TAU_S)
        self._mean += alpha * (dirs - self._mean)
        norms = np.linalg.norm(self._mean, axis=1, keepdims=True)
        self._mean = np.where(norms > 1e-6, self._mean / np.maximum(norms, 1e-6), dirs)
        s = max(0.0, float(scale))
        out = p.copy()
        for k, (a, b, carried) in enumerate(_BONES):
            if lengths[k] <= 1e-6:
                continue
            want = self._mean[k] + s * (dirs[k] - self._mean[k])
            n = float(np.linalg.norm(want))
            if n < 1e-6:
                continue
            target = out[a] + want / n * lengths[k]
            shift = target - out[b]
            out[b] = target
            for c in carried:
                out[c] += shift
        return [(float(q[0]), float(q[1]), float(q[2]), float(j[3])) for q, j in zip(out, joints, strict=True)]


__all__ = ["LimbEnergyScaler"]
