"""
Skalitz Studio — local development viewer for the Skalitz Tracking Engine (never packaged, never imported by the app).

PlayStation 4 Camera exclusive: shows live how the PS4 Camera stereo pair sees the room, in tabs: an overview grid,
RGB with the SkalitzTracker skeleton and joint depth, the stereo depth heatmap with click-to-probe, a 3D scene
(point cloud of what the stereo pair has captured, the skeleton, floor and camera) that turns with the mouse, a
top-down X x Z radar and stereo/kinematics telemetry. It does not write to the game's shared memory and does not save
the app configuration.

    SkalitzStudio.exe                        (eye and orientation from the app settings; PS4 Camera only)
    py LegacyPSCam_Sensor/tools/skalitz_studio.py --eye right

Depth uses the stereo calibration of skalitz/vision/stereo_matcher.py (CUH-ZEY2, 2026-12-20: f = 815 px,
B = 80.4 mm at 1280 px width, fixed offset d0 ~ 0): Z = f*B / (disparity - d0).
Keys: 1-6 / Tab views | Q/Esc quit | Space/P freeze | R SGBM fast/hq | M silhouette | C recalibrate | O rotate 90
      S snapshot | 3D view: drag rotate, right-drag pan, wheel zoom, double-click reset, T shade, A memory
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from skalitz.kinematics.landmarks import KINECT_CONNECTIONS  # noqa: E402
from skalitz.vision.stereo_matcher import (  # noqa: E402
    NOMINAL_FOCAL_AT_1280,
    NOMINAL_REF_W,
    PS4_STEREO_BASELINE_M,
    StereoDepthEngine,
    geometric_stereo_eye,
)

WINDOW = "Skalitz Studio"
CANVAS_W, CANVAS_H = 1280, 800            # view area (below the tab bar)
TAB_H = 34
PANEL_W, PANEL_H = CANVAS_W // 2, CANVAS_H // 2
Z_NEAR_M, Z_FAR_M = 0.70, 3.80            # heatmap range
CLOUD_MIN_Z, CLOUD_MAX_Z = 0.40, 6.00     # points kept in the 3D scene
STEREO_FB = NOMINAL_FOCAL_AT_1280 * PS4_STEREO_BASELINE_M   # px*m at 1280 px width (calibrated: 65.53)
STEREO_D0_PX = 0.0   # fixed disparity offset between the two eye crops at 1280 px (measured ~0 on 2026-12-20)
PS4_HFOV_DEG = math.degrees(2.0 * math.atan(NOMINAL_REF_W * 0.5 / NOMINAL_FOCAL_AT_1280))   # ~76.3 deg
PERSON_DEPTH_BAND_M = 0.6   # silhouette pixels farther than this from the body's median depth are the wall behind
ROOM_MAX_GRAY = 165         # the room stays mid-grey so the person, drawn near pure white, stands out
SKELETON_GRAY = (150, 150, 150)
JOINT_GRAY = (205, 205, 205)
# Dense stereo of the studio: width, height, numDisparities, block size. Measured on the PS4 Camera (1280x800 capture,
# static room, 90 frames): the wall behind the dancer moved 11.6 cm (median) / 55 cm (worst 10%) frame to frame with
# the old 160x100 matcher, 4.3 cm / 9.8 cm with HQ below. A high uniqueness ratio drops the ambiguous matches of
# plain walls instead of letting them flip between wrong depths.
SGBM_FAST = (320, 200, 48, 5)
SGBM_HQ = (640, 400, 64, 9)
SGBM_UNIQUENESS = 18
CLOUD_GRID_W = 320           # depth is averaged down to this width for the 3D scene, the room memory and the planes
SNAPSHOT_DIR = Path(tempfile.gettempdir()) / "lpscam_studio_snapshots"

TABS = (("overview", "1 Overview"), ("rgb", "2 RGB"), ("depth", "3 Depth"), ("3d", "4 3D"),
        ("radar", "5 Radar"), ("telemetry", "6 Telemetry"))

# Kinect v2 25-joint indices (skalitz/kinematics/landmarks.py JointType order)
J_HIP_C, J_SPINE, J_SH_C, J_HEAD = 0, 1, 20, 3   # SpineBase, SpineMid, SpineShoulder, Head
J_SH_L, J_WRIST_L, J_SH_R, J_WRIST_R = 4, 6, 8, 10
J_FOOT_L, J_FOOT_R = 15, 19


# ============================================================== depth helpers
def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


_MATCHERS: Dict[Tuple[bool, int], Any] = {}


def _studio_matcher(hq: bool):
    """One SGBM matcher per quality and per thread (OpenCV matchers are not safe to share between threads)."""
    key = (bool(hq), threading.get_ident())
    m = _MATCHERS.get(key)
    if m is None:
        _w, _h, nd, bs = SGBM_HQ if hq else SGBM_FAST
        m = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=64 * bs * bs if hq else 48 * bs * bs,
            disp12MaxDiff=1, uniquenessRatio=SGBM_UNIQUENESS, speckleWindowSize=150 if hq else 60, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        _MATCHERS[key] = m
    return m


def compute_disparity(
    primary: np.ndarray, secondary: np.ndarray, stereo_eye: str, hq: bool
) -> Tuple[np.ndarray, float]:
    """
    Dense SGBM disparity aligned to the PRIMARY image, in pixels at 1280 px width (<= 0 = no match).
    When the primary eye is the right camera of the pair, both images are flipped so the matcher still sees a
    left/right pair, and the result is flipped back onto the primary image.
    """
    w_s, h_s, ndisp, _bs = SGBM_HQ if hq else SGBM_FAST
    matcher = _studio_matcher(hq)
    pm = cv2.resize(_to_gray(primary), (w_s, h_s), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(_to_gray(secondary), (w_s, h_s), interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    if stereo_eye == "left":
        disp16 = StereoDepthEngine._sgbm_full_width(matcher, ndisp, pm, sm)
    else:
        disp16 = cv2.flip(StereoDepthEngine._sgbm_full_width(matcher, ndisp, cv2.flip(pm, 1), cv2.flip(sm, 1)), 1)
    ms = (time.perf_counter() - t0) * 1000.0
    disp = disp16.astype(np.float32) / 16.0
    disp[disp <= 0.0] = 0.0
    return disp * (NOMINAL_REF_W / float(w_s)), ms


def reduce_disparity(disp: np.ndarray, max_w: int = CLOUD_GRID_W) -> np.ndarray:
    """Averages the valid disparities of each f x f block (needs half of them valid): less noise, fewer points."""
    h, w = disp.shape
    f = w // max_w
    if f <= 1:
        return disp
    hh, ww = h // f, w // f
    blocks = disp[:hh * f, :ww * f].reshape(hh, f, ww, f)
    valid = blocks > 0.0
    count = valid.sum(axis=(1, 3))
    total = np.where(valid, blocks, 0.0).sum(axis=(1, 3))
    out = np.zeros((hh, ww), np.float32)
    ok = count >= (f * f) // 2
    out[ok] = total[ok] / count[ok]
    return out


def disparity_to_z(disp_1280: np.ndarray, fb: float = STEREO_FB, d0: float = STEREO_D0_PX) -> np.ndarray:
    z = np.zeros_like(disp_1280, dtype=np.float32)
    eff = disp_1280 - d0
    valid = (disp_1280 > 0.0) & (eff > 0.0)
    z[valid] = fb / eff[valid]
    return z


def colorize_depth(z: np.ndarray) -> np.ndarray:
    """TURBO heatmap over 0.70-3.80 m (near = red, far = blue); no depth or out of range = pure black."""
    norm = np.clip((z - Z_NEAR_M) / (Z_FAR_M - Z_NEAR_M), 0.0, 1.0)
    img = cv2.applyColorMap((255.0 * (1.0 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[(z <= 0.0) | (z < Z_NEAR_M * 0.85) | (z > Z_FAR_M * 1.15)] = 0
    return img


def probe_patch(disp_1280: np.ndarray, nx: float, ny: float, half: int = 3) -> Tuple[Optional[float], Optional[float]]:
    """Median disparity (1280 scale) and Z of the valid pixels in a 7x7 patch at normalized (nx, ny)."""
    h, w = disp_1280.shape[:2]
    cx = int(min(w - 1, max(0, round(nx * (w - 1)))))
    cy = int(min(h - 1, max(0, round(ny * (h - 1)))))
    patch = disp_1280[max(0, cy - half): cy + half + 1, max(0, cx - half): cx + half + 1]
    vals = patch[patch > 0.0]
    if vals.size == 0:
        return None, None
    d = float(np.median(vals))
    eff = d - STEREO_D0_PX
    return d, (STEREO_FB / eff if eff > 0.0 else None)


def focal_at_1280(is_pscam: bool = True) -> float:
    """Calibrated focal length in px at 1280 px width for the PlayStation 4 Camera."""
    return NOMINAL_FOCAL_AT_1280


def unproject(nx, ny, z, aspect_hw: float, f1280: float):
    """
    Camera-space metres from normalized raw-image coordinates (arrays or scalars).
    Kinect convention: +X = left of the raw image (the viewer's right in the mirrored view), +Y = up, +Z = away.
    """
    k = NOMINAL_REF_W / f1280
    x = (0.5 - nx) * k * z
    y = (0.5 - ny) * k * aspect_hw * z
    return x, y, z


# ============================================================== 3D scene
class OrbitView:
    """Virtual camera orbiting a target point; yaw/pitch in radians, `dist` in metres."""

    HOME = (0.0, 0.32, 2.6, (0.0, -0.15, 2.0))

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.yaw, self.pitch, self.dist, target = self.HOME
        self.target = np.array(target, np.float64)

    def rotation(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
        return rx @ ry

    def project(self, pts: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Screen x, y and view depth of N x 3 world points (depth <= 0.05 means behind the virtual camera)."""
        q = (np.asarray(pts, np.float64) - self.target) @ self.rotation().T
        zc = q[:, 2] + self.dist
        f = 0.85 * w
        safe = np.where(zc > 0.05, zc, 1.0)
        return w * 0.5 + f * q[:, 0] / safe, h * 0.5 - f * q[:, 1] / safe, zc

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.008  # the near side follows the mouse
        self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.45, 1.45))

    def pan(self, dx: float, dy: float) -> None:
        r = self.rotation()
        step = self.dist * 0.0016
        self.target += (-dx * r[0] + dy * r[1]) * step

    def zoom(self, steps: float) -> None:
        self.dist = float(np.clip(self.dist * (0.88 ** steps), 0.3, 12.0))


def gray_shade(lum: np.ndarray, z: np.ndarray, by_depth: bool) -> np.ndarray:
    """
    Black-and-white point shade: the camera brightness dimmed with distance (default), or distance only
    (near = white, far = dark). Returns an H x W x 3 uint8 image.
    """
    near = np.clip(1.0 - (z - Z_NEAR_M) / (CLOUD_MAX_Z - Z_NEAR_M), 0.0, 1.0)
    if by_depth:
        v = 40.0 + 215.0 * near
    else:
        v = (0.25 + 0.75 * lum.astype(np.float32) / 255.0) * (0.45 + 0.55 * near) * 255.0
    g = np.clip(v, 0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def clean_depth(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Drops "flying pixels": SGBM blends the depth of a near edge (an arm, the body outline) with the wall behind,
    which shows as streaks between them. A pixel whose 3x3 neighbourhood spans more than ~8% of its distance
    is on such an edge and is left out.
    """
    k = np.ones((3, 3), np.uint8)
    zmax = cv2.dilate(np.where(valid, z, 0.0).astype(np.float32), k)
    zmin = cv2.erode(np.where(valid, z, 99.0).astype(np.float32), k)
    return valid & ((zmax - zmin) <= 0.08 * z + 0.05)


class DepthStabilizer:
    """
    Per-pixel room depth that only shows what was seen consistently. A pixel needs MIN_HITS agreeing frames to
    appear (this removes the frame-to-frame SGBM flicker), is averaged while it keeps agreeing, and is replaced
    when the room really changes. Pixels stay known when they are hidden (the room memory). The tracked person
    is never learned, so they leave no trail.
    """

    MIN_HITS = 4
    MAX_HITS = 30

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.z: Optional[np.ndarray] = None
        self.lum: Optional[np.ndarray] = None
        self.hits: Optional[np.ndarray] = None

    @staticmethod
    def tolerance(z: np.ndarray) -> np.ndarray:
        """Stereo depth error grows with the square of the distance: 6 cm at 1.5 m, 10 cm at 2 m, 20 cm at 3 m."""
        return 0.02 + 0.02 * z * z

    def update(self, z: np.ndarray, valid: np.ndarray, lum: np.ndarray, exclude: np.ndarray) -> None:
        if self.z is None or self.z.shape != z.shape:
            self.z = np.zeros(z.shape, np.float32)
            self.lum = np.zeros(z.shape, np.uint8)
            self.hits = np.zeros(z.shape, np.int16)
        learn = valid & ~exclude
        known = self.hits > 0
        agree = learn & known & (np.abs(z - self.z) <= self.tolerance(z))
        fresh = learn & ~known
        clash = learn & known & ~agree
        # Running mean while the pixel agrees (the longer it is seen, the steadier), never slower than 8% a frame
        rate = np.maximum(0.08, 1.0 / (self.hits[agree].astype(np.float32) + 1.0))
        self.z[agree] += rate * (z[agree] - self.z[agree])
        self.lum[agree] = ((self.lum[agree].astype(np.uint16) * 3 + lum[agree]) // 4).astype(np.uint8)
        self.hits[agree] = np.minimum(self.hits[agree] + 1, self.MAX_HITS)
        self.hits[clash] -= 2
        replace = fresh | (clash & (self.hits <= 0))
        self.z[replace] = z[replace]
        self.lum[replace] = lum[replace]
        self.hits[replace] = 1

    def stable(self) -> Optional[np.ndarray]:
        return None if self.hits is None else self.hits >= self.MIN_HITS


class _Plane:
    __slots__ = ("n", "d", "count", "miss")

    def __init__(self, n: np.ndarray, d: float, count: int):
        self.n, self.d, self.count, self.miss = n, float(d), int(count), 0


class RoomPlanes:
    """
    The big flat surfaces of the room (walls, floor, ceiling, a table top), found by RANSAC in the stable room
    depth. Points within the stereo error of a plane are put exactly on it, and small holes inside a plane (plain
    paint gives the matcher nothing to hold on to) are filled, so a still wall shows as a still, smooth surface.
    The planes are refitted every few frames and blended with the previous fit, so they do not wobble either.
    """

    MAX_PLANES = 6
    REFIT_EVERY = 8
    MIN_SHARE = 0.05          # a plane must hold at least 5% of the room points
    MIN_POINTS = 300
    MIN_DISTANCE = 0.35       # metres from the camera to the plane
    MIN_VIEW_COS = 0.12       # no snapping where a plane is seen nearly edge-on (its depth is ill-defined there)

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.planes: List[_Plane] = []
        self._tick = 0

    @staticmethod
    def tolerance(z: np.ndarray) -> np.ndarray:
        return 0.015 + 0.012 * z * z     # 4 cm at 1.5 m, 6 cm at 2 m, 12 cm at 3 m

    @staticmethod
    def residual(pts: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
        """
        Distance from each point to the plane ALONG ITS VIEWING RAY (metres of depth), which is how stereo error
        behaves. The plain perpendicular distance would make a floor seen at a grazing angle a thick slab that
        swallows the foot of every wall.
        """
        cos_z = np.abs(pts @ n) / np.maximum(pts[:, 2], 1e-6)        # |n . ray| with ray = p / z
        return np.abs(pts @ n + d) / np.maximum(cos_z, 0.05)

    @staticmethod
    def _least_squares(sel: np.ndarray) -> Tuple[np.ndarray, float]:
        """Plane through the points (SVD), its normal turned towards the camera (one sign per plane)."""
        c = sel.mean(axis=0)
        _u, _s, vt = np.linalg.svd(sel - c, full_matrices=False)
        n = vt[2]
        d = -float(n @ c)
        return (-n, -d) if d < 0 else (n, d)

    def _refine(self, pts: np.ndarray, tol: np.ndarray, n: np.ndarray, d: float,
                free: np.ndarray) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
        """Least-squares refit of a known plane on its own inliers (deterministic: steady input, steady plane)."""
        for _ in range(2):
            inl = free & (self.residual(pts, n, d) < tol)
            if int(inl.sum()) < self.MIN_POINTS:
                return None
            n, d = self._least_squares(pts[inl])
        return n, d, free & (self.residual(pts, n, d) < tol)

    def fit(self, pts: np.ndarray, total: Optional[int] = None,
            known: Optional[List[Tuple[np.ndarray, float]]] = None) -> List[Tuple[np.ndarray, float, int]]:
        """New planes by RANSAC, biggest first; `known` planes (and near copies of them) are not reported again."""
        found: List[Tuple[np.ndarray, float, int]] = []
        seen = list(known or [])
        remaining = pts
        min_in = max(self.MIN_POINTS, int(self.MIN_SHARE * (total or len(pts))))
        for _ in range(self.MAX_PLANES):
            if len(remaining) < min_in:
                break
            sample = remaining
            if len(sample) > 6000:
                sample = remaining[self.rng.choice(len(remaining), 6000, replace=False)]
            tol_s = self.tolerance(sample[:, 2])
            best: Optional[Tuple[int, np.ndarray, float]] = None
            for _it in range(120):
                p0, p1, p2 = sample[self.rng.choice(len(sample), 3, replace=False)]
                n = np.cross(p1 - p0, p2 - p0)
                nn = float(np.linalg.norm(n))
                if nn < 1e-9:
                    continue
                n = n / nn
                d = -float(n @ p0)
                cnt = int(np.count_nonzero(self.residual(sample, n, d) < tol_s))
                if best is None or cnt > best[0]:
                    best = (cnt, n, d)
            if best is None:
                break
            tol_r = self.tolerance(remaining[:, 2])
            ref = self._refine(remaining, tol_r, best[1], best[2], np.ones(len(remaining), bool))
            if ref is None or int(ref[2].sum()) < min_in:
                break
            n, d, inl = ref
            # The rest of a wall already found (just outside the tolerance) is the same wall, not a new plane;
            # a "plane" passing within 35 cm of the camera is an artefact, not a wall, floor or ceiling
            if d >= self.MIN_DISTANCE and not any(float(n @ fn) > 0.97 and abs(d - fd) < 0.10 for fn, fd in seen):
                found.append((n, d, int(inl.sum())))
                seen.append((n, d))
            remaining = remaining[~inl]
        return found

    def update(self, pts: np.ndarray) -> None:
        self._tick += 1
        if self.planes and (self._tick % self.REFIT_EVERY) != 1:
            return
        tol = self.tolerance(pts[:, 2])
        free = np.ones(len(pts), bool)
        kept: List[_Plane] = []
        for pl in sorted(self.planes, key=lambda p: -p.count):
            ref = self._refine(pts, tol, pl.n, pl.d, free)
            if ref is None:
                pl.miss += 1          # hidden for a refit (someone walked past): kept a little longer
                if pl.miss <= 2:
                    kept.append(pl)
                continue
            n, d, inl = ref
            free &= ~inl
            blended = 0.7 * pl.n + 0.3 * n
            pl.n = blended / float(np.linalg.norm(blended))
            pl.d = 0.7 * pl.d + 0.3 * d
            pl.count, pl.miss = int(inl.sum()), 0
            kept.append(pl)
        for n, d, cnt in self.fit(pts[free], total=len(pts), known=[(p.n, p.d) for p in kept]):
            kept.append(_Plane(n, d, cnt))
        self.planes = sorted(kept, key=lambda p: -p.count)[: self.MAX_PLANES]

    def snap(self, rays: np.ndarray, z: np.ndarray, known: np.ndarray, fill_ok: np.ndarray,
             prev: Optional[np.ndarray] = None, fill_px: int = 7) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        rays: H x W x 3 viewing rays (z = 1). Returns (z on the planes, plane index per pixel or -1, filled mask).
        Known pixels within the stereo error of a plane move onto it; unknown pixels inside a plane's patch
        (closing of fill_px) where fill_ok is true get the plane's depth. `prev` is last frame's plane index map:
        a pixel stays on its plane with 2.5x the tolerance and a filled pixel stays filled, so the edges of a wall
        do not blink.
        """
        z_out = z.copy()
        plane_id = np.full(z.shape, -1, np.int8)
        filled = np.zeros(z.shape, bool)
        best_err = np.full(z.shape, np.inf, np.float32)
        tol = self.tolerance(z)
        has_prev = prev is not None and prev.shape == z.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fill_px, fill_px))
        ray_len = np.linalg.norm(rays, axis=2)
        for k, pl in enumerate(self.planes):
            denom = rays @ pl.n
            with np.errstate(divide="ignore", invalid="ignore"):
                zp = np.where(np.abs(denom) > 1e-6, -pl.d / denom, 0.0).astype(np.float32)
            hit = (zp > CLOUD_MIN_Z) & (zp < CLOUD_MAX_Z) & (np.abs(denom) > self.MIN_VIEW_COS * ray_len)
            mine = (prev == k) if has_prev else np.zeros(z.shape, bool)
            err = np.abs(z - zp)
            take = known & hit & (err < np.where(mine, 2.5 * tol, tol)) & (err < best_err)
            z_out[take] = zp[take]
            best_err[take] = err[take]
            plane_id[take] = k
            patch = cv2.morphologyEx(take.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
            add = (patch | mine) & ~known & ~filled & hit & fill_ok
            z_out[add] = zp[add]
            plane_id[add] = k
            filled |= add
        return z_out, plane_id, filled


def render_cloud(img: np.ndarray, view: OrbitView, pts: np.ndarray, colors: np.ndarray, size: int) -> None:
    """Draws colored points far-to-near (near points win) as size x size squares."""
    if pts.shape[0] == 0:
        return
    h, w = img.shape[:2]
    sx, sy, zc = view.project(pts, w, h)
    keep = (zc > 0.05) & (sx >= 0) & (sx < w - size) & (sy >= 0) & (sy < h - size)
    if not np.any(keep):
        return
    order = np.argsort(-zc[keep])
    xs = sx[keep][order].astype(np.int32)
    ys = sy[keep][order].astype(np.int32)
    cols = colors[keep][order]
    for oy in range(size):
        for ox in range(size):
            img[ys + oy, xs + ox] = cols


def _draw_segments(img: np.ndarray, view: OrbitView, segs: List[Tuple[np.ndarray, np.ndarray]], color, thick=1):
    if not segs:
        return
    h, w = img.shape[:2]
    a = np.array([s[0] for s in segs], np.float64)
    b = np.array([s[1] for s in segs], np.float64)
    ax, ay, az = view.project(a, w, h)
    bx, by, bz = view.project(b, w, h)
    for i in range(len(segs)):
        if az[i] > 0.05 and bz[i] > 0.05:
            cv2.line(img, (int(ax[i]), int(ay[i])), (int(bx[i]), int(by[i])), color, thick, cv2.LINE_AA)


def write_ply(path: Path, pts: np.ndarray, colors_bgr: np.ndarray) -> None:
    """ASCII PLY point cloud (metres, Kinect axes) that Blender / MeshLab open directly."""
    with path.open("w", encoding="ascii") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {pts.shape[0]}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (b, g, r) in zip(pts.tolist(), colors_bgr.tolist(), strict=True):
            fh.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


# ============================================================== drawing utils
def fit_into(img: np.ndarray, w: int, h: int, interp=cv2.INTER_LINEAR) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Letterboxes `img` into a w x h black panel; returns the panel and the image rect (x, y, w, h)."""
    ih, iw = img.shape[:2]
    s = min(w / float(iw), h / float(ih))
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    src = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(src, (nw, nh), interpolation=interp)
    return out, (x0, y0, nw, nh)


def _text(img, s, org, color=(235, 235, 235), scale=0.45, thick=1):
    # Dark outline from shifted copies at the same thickness: a thicker stroke is also wider in some OpenCV
    # builds, which left the end of the outline sticking out past the text.
    x, y = org
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _conf_color(conf: float) -> Tuple[int, int, int]:
    """Grey skeleton: brighter the more confident the joint."""
    if conf >= 0.7:
        return (215, 215, 215)
    if conf >= 0.4:
        return (150, 150, 150)
    return (90, 90, 90)


# ============================================================== app
class StudioApp:
    """Owns the camera and tracker; `step()` returns the window image (tab bar + current view)."""

    def __init__(self, mode: str = "pscam", camera_index: int = 0, eye: str = "right", width: int = 0,
                 height: int = 0, fps: int = 0, camera=None, tracker=None, orientation: int = 0):
        if str(mode or "pscam").strip().lower() != "pscam":
            raise ValueError("Skalitz Studio is exclusive to PlayStation 4 Camera (mode='pscam').")
        self.mode = "pscam"
        self.is_pscam = True
        self.eye = eye
        self.orientation = int(orientation) % 360
        self.frozen = False
        self.hq = True
        self.flatten_planes = True
        self.show_mask = False
        self.tab = "overview"
        self.probe: Optional[Tuple[float, float]] = None   # normalized point in the RAW primary frame
        self.panel_rects: Dict[str, Tuple[int, int, int, int]] = {}   # image rect inside each panel
        self.layout: List[Tuple[str, int, int, int, int]] = []         # (panel, x, y, w, h) in the window
        self.view3d = OrbitView()
        self.gray_by_depth = False   # 3D shade: camera brightness (default) or distance only
        self.cloud_memory = True     # keep what was seen of the room where the current frame has no depth
        self._drag: Optional[Tuple[str, int, int]] = None
        self.show_skeleton = True
        self.depth_enabled = True
        self.room = DepthStabilizer()
        self.planes = RoomPlanes()
        self._plane_prev: Optional[np.ndarray] = None   # plane index per pixel, last frame
        self._room_flat: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None   # (mask, z, lum) on planes
        self._depth_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SkalitzStudioDepth")
        self._rays_key: Optional[Tuple] = None
        self._rays: Optional[np.ndarray] = None
        self.lock = threading.RLock()          # the Qt UI renders while a worker thread commits new frames
        self._actions: deque = deque()         # camera/tracker changes requested by the UI, run by the worker
        self.z_live: Optional[np.ndarray] = None
        self.valid_live: Optional[np.ndarray] = None
        self._floor_y: Optional[float] = None
        self.cfg = self._load_cfg()
        self.cfg["camera_orientation"] = self.orientation
        self.f1280 = focal_at_1280(self.is_pscam)

        if camera is None:
            from sensor.camera_capture import LatestFrameCamera
            from sensor.camera_manager import CameraManager

            ps4_state = CameraManager.get_ps4_camera_state()
            if not (ps4_state.get("active_hw") or ps4_state.get("bootloader") or ps4_state.get("vcam_count")):
                raise RuntimeError(
                    "PlayStation 4 Camera not connected. Connect the PS4 Camera to a USB 3.0 port and click Connect."
                )

            # PS4 Camera at its native 1280x800 per eye: sharper images give the stereo matcher steadier depth
            w = width or 1280
            h = height or 800
            f = fps or 60
            camera = LatestFrameCamera(
                camera_index=camera_index, target_w=w, target_h=h, target_fps=f, is_pscam=True,
                orientation=self.orientation, ps4_eye=eye, anti_motion_blur=True,
            )
            if camera.ps4_backend is None and not (camera.fb_reader and camera.fb_reader.is_connected):
                camera.release()
                raise RuntimeError(
                    "PlayStation 4 Camera stereo backend unavailable (refusing to fall back to a standard webcam)."
                )
        self.camera = camera
        if tracker is None:
            from pose_backends import create_pose_backend
            from skalitz.engine.tracker import SkalitzTracker

            tracker = SkalitzTracker(cfg=self.cfg, max_players=1,
                                     target_height_m=float(self.cfg.get("target_height_m", 1.75)),
                                     backend_factory=create_pose_backend)
            tracker.stereo_mode = "sparse_metric"
        self.tracker = tracker

        # Last results (kept while frozen)
        self.frame: Optional[np.ndarray] = None
        self.secondary: Optional[np.ndarray] = None
        self.player = None
        self.disp: Optional[np.ndarray] = None
        self.sgbm_ms = 0.0
        self.track_fps = 0.0
        self._last_track_ts: Optional[float] = None
        self.track_ms = 0.0

    def _load_cfg(self) -> Dict[str, Any]:
        cfg = load_app_settings()
        cfg["camera_mode"] = self.mode
        cfg["max_players"] = 1
        return cfg

    # ------------------------------------------------------------------ input
    def stereo_eye(self) -> Optional[str]:
        return geometric_stereo_eye(self.eye, self.orientation) if self.is_pscam else None

    def read_camera(self) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """The next new frame (and the other eye on the PS4 Camera), without touching the shown state."""
        if self.is_pscam and hasattr(self.camera, "read_synced"):
            ret, frame, secondary, _fps = self.camera.read_synced(only_new=True)
        else:
            ret, frame, _fps = self.camera.read(only_new=True)
            secondary = None
        if not ret or frame is None:
            return None
        return frame, secondary

    def compute(self, frame: np.ndarray, secondary: Optional[np.ndarray]) -> Dict[str, Any]:
        """Tracker + stereo depth for one frame (worker thread; nothing shown changes until commit())."""
        # Stereo depth runs next to the tracker (both release the GIL), so a frame costs the slower of the two
        depth_job = None
        st_eye = self.stereo_eye()
        if self.depth_enabled and self.is_pscam and secondary is not None and st_eye is not None:
            depth_job = self._depth_pool.submit(compute_disparity, frame, secondary, st_eye, self.hq)
        t0 = time.perf_counter()
        kwargs = {}
        if self.is_pscam and secondary is not None:
            kwargs = {"frame_left": secondary, "primary_eye": self.eye}
        try:
            multi = self.tracker.process_frame_multi(frame, **kwargs)
        finally:
            track_ms = (time.perf_counter() - t0) * 1000.0
            disp, sgbm_ms = depth_job.result() if depth_job is not None else (None, 0.0)
        return {"player": multi.primary_player, "disp": disp, "sgbm_ms": sgbm_ms, "track_ms": track_ms}

    def commit(self, frame: np.ndarray, secondary: Optional[np.ndarray], res: Dict[str, Any]) -> None:
        with self.lock:
            self.frame, self.secondary = frame, secondary
            self.player = res["player"]
            self.track_ms = res["track_ms"]
            now = time.perf_counter()
            if self._last_track_ts is not None:
                inst = 1.0 / max(1e-4, now - self._last_track_ts)
                self.track_fps = inst if self.track_fps <= 0 else 0.9 * self.track_fps + 0.1 * inst
            self._last_track_ts = now
            self.disp, self.sgbm_ms = res["disp"], res["sgbm_ms"]
            self._update_depth_state()

    def _update_depth_state(self) -> None:
        if self.disp is None:
            self.z_live = self.valid_live = None
            return
        z = disparity_to_z(reduce_disparity(self.disp))
        valid = clean_depth(z, (z >= CLOUD_MIN_Z) & (z <= CLOUD_MAX_Z))
        self.z_live, self.valid_live = z, valid
        lum = cv2.resize(_to_gray(self.frame), (z.shape[1], z.shape[0]), interpolation=cv2.INTER_AREA)
        person = self.person_mask(z, valid)
        self.room.update(z, valid, lum, person)
        stable = self.room.stable()
        self._room_flat = None
        if stable is None or not np.any(stable):
            self._plane_prev = None
            return
        rays = self.rays(z.shape)
        gy, gx = np.nonzero(stable)
        if gy.size > 20000:
            keep = np.linspace(0, gy.size - 1, 20000).astype(np.intp)
            gy, gx = gy[keep], gx[keep]
        self.planes.update(rays[gy, gx] * self.room.z[gy, gx, None])
        if self.planes.planes:
            room = stable & ~person
            rz, plane_id, filled = self.planes.snap(rays, self.room.z, room, ~person & ~stable, prev=self._plane_prev)
            self._plane_prev = plane_id
            self._room_flat = (room | filled, rz, np.where(filled, lum, self.room.lum))
        else:
            self._plane_prev = None

    def rays(self, shape: Tuple[int, int]) -> np.ndarray:
        """H x W x 3 viewing rays (z = 1) of the depth grid, the same geometry as unproject()."""
        key = (shape, self.aspect_hw(), self.f1280)
        if self._rays_key != key or self._rays is None:
            hh, ww = shape
            nx = (np.arange(ww, dtype=np.float32) + 0.5) / ww
            ny = (np.arange(hh, dtype=np.float32) + 0.5) / hh
            k = NOMINAL_REF_W / self.f1280
            rx = np.broadcast_to((0.5 - nx)[None, :] * k, shape)
            ry = np.broadcast_to((0.5 - ny)[:, None] * k * self.aspect_hw(), shape)
            self._rays = np.stack([rx, ry, np.ones(shape, np.float32)], axis=2).astype(np.float32)
            self._rays_key = key
        return self._rays

    def queue(self, fn) -> None:
        """Runs `fn` on the worker thread between frames (camera and tracker are not thread-safe)."""
        self._actions.append(fn)

    def run_actions(self) -> None:
        while self._actions:
            fn = self._actions.popleft()
            try:
                fn()
            except Exception as e:
                print(f"[STUDIO] action failed: {e}")

    def reset_memory(self) -> None:
        with self.lock:
            self.room.reset()
            self.planes.reset()
            self._plane_prev = None
            self._room_flat = None
            self._floor_y = None

    # --------------------------------------------------------------- helpers
    def slot(self):
        idx = getattr(self.player, "slot_index", 0) if self.player is not None else 0
        return self.tracker.slots[idx]

    def joint_z(self, j: int) -> Optional[float]:
        p = self.player
        if p is None or not p.kinect_joints or j >= len(p.kinect_joints):
            return None
        z = float(p.kinect_joints[j][2])
        return z if math.isfinite(z) and z > 0 else None

    def aspect_hw(self) -> float:
        if self.frame is None:
            return 0.625
        h, w = self.frame.shape[:2]
        return h / float(w)

    def probe_reading(self) -> Dict[str, Any]:
        if self.probe is None or self.frame is None:
            return {}
        nx, ny = self.probe
        h, w = self.frame.shape[:2]
        out: Dict[str, Any] = {"pixel": [int(nx * (w - 1)), int(ny * (h - 1))]}
        if self.disp is not None:
            d, z = probe_patch(self.disp, nx, ny)
            out["disp_1280"] = d
            out["z_m"] = z
            if z is not None:
                x, y, _ = unproject(nx, ny, z, self.aspect_hw(), self.f1280)
                out["x_m"], out["y_m"] = float(x), float(y)
        return out

    def stereo_coverage(self) -> Optional[float]:
        if self.disp is None:
            return None
        return float(np.count_nonzero(self.disp > 0.0)) / float(self.disp.size)

    def skeleton_3d(self) -> Optional[List[Optional[np.ndarray]]]:
        """Joints in camera space from their image position and tracked Z (lines up with the point cloud)."""
        p = self.player
        if p is None or not p.pixel_joints or not p.kinect_joints or self.frame is None:
            return None
        h, w = self.frame.shape[:2]
        out: List[Optional[np.ndarray]] = []
        for j, (px, py, conf) in enumerate(p.pixel_joints):
            z = self.joint_z(j)
            if z is None or conf <= 0.05:
                out.append(None)
                continue
            x, y, z = unproject(px / max(1.0, w - 1.0), py / max(1.0, h - 1.0), z, self.aspect_hw(), self.f1280)
            out.append(np.array([x, y, z], np.float64))
        return out

    def person_mask(self, z: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """
        Depth-grid pixels that belong to the tracked person: the tracker silhouette (or one drawn from the
        skeleton when there is none), kept only near the body's median depth so it never spills onto the wall.
        """
        hh, ww = z.shape
        p = self.player
        none = np.zeros((hh, ww), bool)
        if p is None or self.frame is None:
            return none
        base = None
        if getattr(p, "body_mask", None) is not None:
            base = cv2.resize(p.body_mask, (ww, hh), interpolation=cv2.INTER_NEAREST) >= 64
        if (base is None or np.count_nonzero(base) < 10) and p.pixel_joints:
            h, w = self.frame.shape[:2]
            sk = np.zeros((hh, ww), np.uint8)
            pts = [(int(px * ww / w), int(py * hh / h), c) for px, py, c in p.pixel_joints]
            thick = max(2, int(0.07 * ww))
            for a, b in KINECT_CONNECTIONS:
                if a < len(pts) and b < len(pts) and pts[a][2] > 0.05 and pts[b][2] > 0.05:
                    cv2.line(sk, pts[a][:2], pts[b][:2], 1, thick)
            if len(pts) > J_HEAD and pts[J_HEAD][2] > 0.05:
                cv2.circle(sk, pts[J_HEAD][:2], int(thick * 0.9), 1, -1)
            base = sk.astype(bool)
        if base is None:
            return none
        cand = base & valid
        if np.count_nonzero(cand) < 10:
            return cand
        z_body = float(np.median(z[cand]))
        return cand & (np.abs(z - z_body) < PERSON_DEPTH_BAND_M)

    def point_cloud(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        N x 3 points, N x 3 BGR colours and an N-long person flag. Black and white: the room in mid-grey from the
        depth stabilizer (parts hidden right now dimmer), the tracked person near pure white from the live depth.
        """
        if self.disp is None or self.z_live is None:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0, bool)
        z, valid = self.z_live, self.valid_live
        hh, ww = z.shape
        lum = cv2.resize(_to_gray(self.frame), (ww, hh), interpolation=cv2.INTER_AREA)
        person = self.person_mask(z, valid)
        zz = z.copy()
        cc = np.zeros((hh, ww, 3), np.uint8)
        # The person: live depth, near pure white
        white = np.clip(215.0 + 40.0 * lum[person].astype(np.float32) / 255.0, 0, 255).astype(np.uint8)
        cc[person] = white[:, None]
        use = person.copy()
        # The room: only what the stabilizer has seen consistently, mid-grey; parts hidden right now dimmer
        stable = self.room.stable()
        if stable is not None and stable.shape == z.shape:
            room_z, room_lum = self.room.z, self.room.lum
            room = stable & ~person
            if self.flatten_planes and self._room_flat is not None and self._room_flat[0].shape == z.shape:
                # Walls, floor and ceiling: points on a plane sit exactly on it, small holes in it are filled
                room, room_z, room_lum = self._room_flat
                room = room & ~person
            if not self.cloud_memory:
                room &= valid
            zz[room] = room_z[room]
            shade = gray_shade(room_lum, room_z, self.gray_by_depth).astype(np.float32)
            shade *= ROOM_MAX_GRAY / 255.0
            shade[~valid] *= 0.55
            cc[room] = shade[room].astype(np.uint8)
            use |= room
        gy, gx = np.nonzero(use)
        nx = (gx + 0.5) / float(ww)
        ny = (gy + 0.5) / float(hh)
        x, y, zv = unproject(nx, ny, zz[gy, gx], self.aspect_hw(), self.f1280)
        return np.stack([x, y, zv], axis=1), cc[gy, gx], person[gy, gx]

    def floor_y(self, skel: Optional[List[Optional[np.ndarray]]]) -> float:
        feet = [skel[j][1] for j in (J_FOOT_L, J_FOOT_R) if skel and j < len(skel) and skel[j] is not None]
        if feet:
            y = float(min(feet))
            self._floor_y = y if self._floor_y is None else 0.9 * self._floor_y + 0.1 * y
        return self._floor_y if self._floor_y is not None else -1.0

    # ---------------------------------------------------------------- panels
    def panel_rgb(self, pw: int, ph: int) -> np.ndarray:
        frame = self.frame
        h, w = frame.shape[:2]
        view = cv2.flip(frame, 1)   # display only: the tracker always gets the raw, unmirrored frame
        p = self.player
        if self.show_mask and p is not None and p.body_mask is not None:
            m = cv2.resize(p.body_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            m = cv2.flip(m, 1) >= 64
            tint = view.copy()
            tint[m] = (0.45 * tint[m] + 0.55 * np.array([230, 200, 40])).astype(np.uint8)
            view = tint
        panel, rect = fit_into(view, pw, ph)
        self.panel_rects["rgb"] = rect
        x0, y0, rw, rh = rect
        sx, sy = rw / float(w), rh / float(h)

        def to_panel(px: float, py: float) -> Tuple[int, int]:
            return int(x0 + (w - 1 - px) * sx), int(y0 + py * sy)

        if p is not None and p.pixel_joints and self.show_skeleton:
            pj = p.pixel_joints
            for a, b in KINECT_CONNECTIONS:
                if a < len(pj) and b < len(pj) and pj[a][2] > 0.05 and pj[b][2] > 0.05:
                    cv2.line(panel, to_panel(pj[a][0], pj[a][1]), to_panel(pj[b][0], pj[b][1]),
                             _conf_color(min(pj[a][2], pj[b][2])), 2, cv2.LINE_AA)
            for j in range(len(pj)):
                if pj[j][2] > 0.05:
                    cv2.circle(panel, to_panel(pj[j][0], pj[j][1]), 3, _conf_color(pj[j][2]), -1, cv2.LINE_AA)
            for j, label in ((J_HEAD, "head"), (J_SH_L, "shL"), (J_SH_R, "shR")):
                z = self.joint_z(j)
                if z is not None and j < len(pj):
                    px, py = to_panel(pj[j][0], pj[j][1])
                    _text(panel, f"{label} {z:.2f}m", (px + 6, py - 4), scale=0.4)
            for wj, sj, label in ((J_WRIST_L, J_SH_L, "wL"), (J_WRIST_R, J_SH_R, "wR")):
                zw, zs = self.joint_z(wj), self.joint_z(sj)
                if zw is not None and wj < len(pj):
                    px, py = to_panel(pj[wj][0], pj[wj][1])
                    s = f"{label} {zw:.2f}m"
                    color = (235, 235, 235)
                    if zs is not None:
                        dz = zw - zs
                        s += f" dZ {dz:+.2f}"
                        if dz < -0.25:
                            color = (255, 255, 255)   # hand clearly in front of the shoulder (punch)
                    _text(panel, s, (px + 6, py + 14), color=color, scale=0.4)
        elif p is None:
            _text(panel, "no dancer tracked", (12, ph - 14), color=(60, 180, 255))
        self._draw_probe_mark(panel, "rgb")
        _text(panel, "RGB + skeleton (mirrored view)" + ("  [mask]" if self.show_mask else ""), (10, 20))
        return panel

    def panel_depth(self, pw: int, ph: int) -> np.ndarray:
        if self.disp is None:
            p = self.player
            mask = None
            if p is not None and p.body_mask is not None:
                mask = cv2.applyColorMap(p.body_mask, cv2.COLORMAP_BONE)
            src = cv2.flip(mask, 1) if mask is not None else np.zeros((240, 320, 3), np.uint8)
            panel, rect = fit_into(src, pw, ph, interp=cv2.INTER_NEAREST)
            self.panel_rects["depth"] = rect
            _text(panel, self._no_depth_reason() + (" - player mask" if not self.is_pscam else ""), (10, 20),
                  color=(60, 200, 255))
            return panel
        z = disparity_to_z(self.disp)
        heat = cv2.flip(colorize_depth(z), 1)
        legend_w = 60
        panel, rect = fit_into(heat, pw - legend_w, ph, interp=cv2.INTER_NEAREST)
        full = np.zeros((ph, pw, 3), np.uint8)
        full[:, :pw - legend_w] = panel
        self.panel_rects["depth"] = rect
        self._draw_legend(full)
        self._draw_probe_mark(full, "depth")
        cov = self.stereo_coverage() or 0.0
        sw, sh = (SGBM_HQ if self.hq else SGBM_FAST)[:2]
        _text(full, f"Stereo depth SGBM {'hq' if self.hq else 'fast'} {sw}x{sh} | valid {cov * 100:.0f}%",
              (10, 20))
        return full

    def _no_depth_reason(self) -> str:
        if self.stereo_eye() is None:
            return "No stereo pair at 90/270 degrees (lenses stacked)"
        return "Waiting for the stereo pair..."

    def _draw_legend(self, panel: np.ndarray) -> None:
        ph, pw = panel.shape[:2]
        x0, x1, top, bot = pw - 46, pw - 30, 40, ph - 30
        for y in range(top, bot):
            zz = 0.8 + (3.5 - 0.8) * (y - top) / float(bot - top)
            norm = (zz - Z_NEAR_M) / (Z_FAR_M - Z_NEAR_M)
            c = cv2.applyColorMap(np.array([[int(255 * (1 - norm))]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
            cv2.line(panel, (x0, y), (x1, y), tuple(int(v) for v in c), 1)
        for zz in (0.8, 1.5, 2.0, 2.5, 3.0, 3.5):
            y = int(top + (zz - 0.8) / (3.5 - 0.8) * (bot - top))
            _text(panel, f"{zz:.1f}", (x1 + 2, y + 4), scale=0.35)

    def _draw_probe_mark(self, panel: np.ndarray, which: str) -> None:
        if self.probe is None or which not in self.panel_rects:
            return
        x0, y0, rw, rh = self.panel_rects[which]
        px = int(x0 + (1.0 - self.probe[0]) * rw)
        py = int(y0 + self.probe[1] * rh)
        cv2.drawMarker(panel, (px, py), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        r = self.probe_reading()
        if r.get("z_m") is not None:
            _text(panel, f"{r['z_m']:.2f}m", (px + 8, py - 8), color=(255, 120, 255))

    def panel_3d(self, pw: int, ph: int) -> np.ndarray:
        img = np.full((ph, pw, 3), 22, np.uint8)
        view = self.view3d
        skel = self.skeleton_3d()
        floor = self.floor_y(skel)
        # Floor grid (0.5 m) and the camera at the origin with its field of view
        grid = []
        for x in np.arange(-2.0, 2.01, 0.5):
            grid.append((np.array([x, floor, 0.5]), np.array([x, floor, 4.5])))
        for z in np.arange(0.5, 4.51, 0.5):
            grid.append((np.array([-2.0, floor, z]), np.array([2.0, floor, z])))
        _draw_segments(img, view, grid, (60, 60, 60))
        hx = math.tan(math.radians(PS4_HFOV_DEG * 0.5)) * 0.4
        hy = hx * self.aspect_hw()
        o = np.zeros(3)
        corners = [np.array([sx * hx, sy * hy, 0.4]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        frustum = [(o, c) for c in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        _draw_segments(img, view, frustum, (200, 200, 200))
        pts, cols, is_person = self.point_cloud()
        size = 2
        render_cloud(img, view, pts[~is_person], cols[~is_person], size=size)
        render_cloud(img, view, pts[is_person], cols[is_person], size=size + 1)   # person on top, a bit bigger
        # Skeleton on top
        if skel and self.show_skeleton:
            bones = [(skel[a], skel[b]) for a, b in KINECT_CONNECTIONS
                     if a < len(skel) and b < len(skel) and skel[a] is not None and skel[b] is not None]
            _draw_segments(img, view, bones, SKELETON_GRAY, 2)
            joints = np.array([j for j in skel if j is not None])
            if joints.size:
                jx, jy, jz = view.project(joints, pw, ph)
                for i in range(len(joints)):
                    if jz[i] > 0.05:
                        cv2.circle(img, (int(jx[i]), int(jy[i])), 4, JOINT_GRAY, -1, cv2.LINE_AA)
        r = self.probe_reading()
        if r.get("z_m") is not None:
            px, py, pz = view.project(np.array([[r["x_m"], r["y_m"], r["z_m"]]]), pw, ph)
            if pz[0] > 0.05:
                cv2.drawMarker(img, (int(px[0]), int(py[0])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        if self.disp is not None:
            title = f"3D scene | {pts.shape[0]} points | person {int(np.count_nonzero(is_person))}"
        else:
            title = f"3D scene | {self._no_depth_reason()}"
        _text(img, title + (" | memory on" if self.cloud_memory else "") + (" | shade: distance" if self.gray_by_depth
                                                                               else ""), (10, 20))
        _text(img, "drag rotate | right-drag pan | wheel zoom | double-click reset | T shade | A memory",
              (10, ph - 12), color=(170, 170, 170), scale=0.4)
        return img

    def panel_radar(self, pw: int, ph: int) -> np.ndarray:
        panel = np.full((ph, pw, 3), 18, np.uint8)
        scale = (ph - 30) / 4.0              # px per metre (Z 0..4 m)
        cx, cy = pw // 2, ph - 12

        def to_px(x_m: float, z_m: float) -> Tuple[int, int]:
            return int(cx + x_m * scale), int(cy - z_m * scale)

        for v in np.arange(0.5, 4.01, 0.5):
            y = to_px(0, v)[1]
            cv2.line(panel, (0, y), (pw, y), (45, 45, 45), 1)
            _text(panel, f"{v:.1f}", (4, y - 2), color=(130, 130, 130), scale=0.35)
        for v in np.arange(-4.0, 4.01, 0.5):
            x = to_px(v, 0)[0]
            if 0 <= x < pw:
                cv2.line(panel, (x, 0), (x, cy), (45, 45, 45), 1)
        half = math.radians(PS4_HFOV_DEG * 0.5)
        for sgn in (-1, 1):
            cv2.line(panel, (cx, cy), to_px(sgn * 4.0 * math.tan(half), 4.0), (90, 90, 90), 1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 5, (220, 220, 220), -1)

        base_z = getattr(self.slot().calibrator, "stereo_baseline_z", None)
        if base_z:
            y = to_px(0, float(base_z))[1]
            for x in range(0, pw, 14):
                cv2.line(panel, (x, y), (x + 7, y), (200, 200, 60), 1)
            _text(panel, f"baseline Z {float(base_z):.2f}m", (pw - 170, y - 4), color=(200, 200, 60), scale=0.4)

        p = self.player
        if p is not None and p.kinect_joints:
            kj = p.kinect_joints

            def pt(j: int) -> Optional[Tuple[int, int]]:
                if j >= len(kj) or not (math.isfinite(kj[j][0]) and math.isfinite(kj[j][2])) or kj[j][2] <= 0:
                    return None
                return to_px(float(kj[j][0]), float(kj[j][2]))

            sl, sr = pt(J_SH_L), pt(J_SH_R)
            if sl and sr:
                cv2.line(panel, sl, sr, (255, 200, 80), 3, cv2.LINE_AA)
            for wj, sp in ((J_WRIST_L, sl), (J_WRIST_R, sr)):
                wp = pt(wj)
                if wp and sp:
                    cv2.line(panel, sp, wp, (80, 220, 80), 2, cv2.LINE_AA)
                    cv2.circle(panel, wp, 5, (80, 255, 80), -1)
            for j, color in ((J_HIP_C, (60, 120, 255)), (J_HEAD, (255, 255, 255))):
                q = pt(j)
                if q:
                    cv2.circle(panel, q, 6, color, -1, cv2.LINE_AA)
        r = self.probe_reading()
        if r.get("z_m") is not None and r.get("x_m") is not None:
            cv2.drawMarker(panel, to_px(r["x_m"], r["z_m"]), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        _text(panel, "Top-down radar X x Z (camera at bottom, +X = viewer's right)", (10, 20))
        return panel

    def panel_telemetry(self, pw: int, ph: int) -> np.ndarray:
        panel = np.full((ph, pw, 3), 12, np.uint8)
        if self.secondary is not None:
            mw, mh = (200, 125) if pw <= PANEL_W else (400, 250)
            mini, _ = fit_into(cv2.flip(self.secondary, 1), mw, mh)
            panel[8:8 + mh, pw - mw - 8:pw - 8] = mini
            _text(panel, "secondary eye", (pw - mw - 4, mh + 21), scale=0.35)
        slot = self.slot()
        cal = slot.calibrator
        eng = self.tracker.stereo_engine
        cov = self.stereo_coverage()
        stereo_joints = None
        if self.player is not None and self.player.kinect_joints and self.disp is not None:
            stereo_joints = 0
            h, w = self.frame.shape[:2]
            for (px, py, conf) in (self.player.pixel_joints or []):
                if conf > 0.05:
                    d, _z = probe_patch(self.disp, px / max(1, w - 1), py / max(1, h - 1), half=1)
                    stereo_joints += int(d is not None)
        bones = getattr(slot.body_cache, "_bones", {})

        def bone(n: str) -> str:
            v = getattr(bones.get(n), "value", None)
            return f"{v:.2f}" if v else "--"

        def fmt(v, u="m") -> str:
            return f"{v:.2f}{u}" if isinstance(v, (int, float)) and v else "--"

        r = self.probe_reading()
        lines = [
            f"Capture FPS {getattr(self.camera, 'measured_fps', 0.0):5.1f} | Track FPS {self.track_fps:5.1f} "
            f"({self.track_ms:.1f} ms) | SGBM {self.sgbm_ms:.1f} ms",
            "Stereo coverage " + (f"{cov * 100:.0f}% px" if cov is not None else "--")
            + (f" | joints with depth {stereo_joints}/20" if stereo_joints is not None else ""),
            f"Baseline Z {fmt(cal.stereo_baseline_z)} | Torso Z {fmt(self.joint_z(J_SPINE))} | "
            f"Head Z {fmt(self.joint_z(J_HEAD))}",
            f"Optics f*B {STEREO_FB:.2f} (f {NOMINAL_FOCAL_AT_1280:.0f} px, B {PS4_STEREO_BASELINE_M * 1000:.1f} mm) | "
            f"d0 {STEREO_D0_PX:+.1f} px",
            f"  vertical_offset {getattr(eng, 'vertical_offset_px', 0.0):+.2f} px | eye {self.eye} -> stereo "
            f"{self.stereo_eye() or 'none'} | rot {self.orientation}",
            f"Room pitch {cal.camera_pitch_deg:+.1f} deg | floor_y {fmt(slot.body_cache.floor_y_norm, '')} | "
            f"tier {getattr(self.player, 'calibration_tier', 'none')}",
            f"Body upper_arm {bone('upper_arm')} | forearm {bone('forearm')} | shoulders {bone('shoulder_width')}",
            "Probe " + (f"px {r['pixel']} | disp {r['disp_1280']:.1f} px | Z {r['z_m']:.2f} m"
                        if r.get("disp_1280") is not None else (f"px {r['pixel']} | no stereo match" if r else "--")),
            "",
            "1-6/Tab views  Q quit  Space freeze  R sgbm  M mask  C recal  O rotate  S snapshot"
            + ("   [FROZEN]" if self.frozen else ""),
        ]
        y = 168 if pw <= PANEL_W else 300
        for s in lines:
            _text(panel, s, (10, y), scale=0.43 if pw <= PANEL_W else 0.6)
            y += 21 if pw <= PANEL_W else 30
        return panel

    def telemetry_items(self) -> List[Tuple[str, str]]:
        """(label, value) pairs for the Qt side panel."""
        with self.lock:
            slot = self.slot()
            cal = slot.calibrator
            bones = getattr(slot.body_cache, "_bones", {})
            cov = self.stereo_coverage()
            stable = self.room.stable()
            r = self.probe_reading()

            def m(v) -> str:
                return f"{v:.2f} m" if isinstance(v, (int, float)) and v else "--"

            def bone(n: str) -> str:
                v = getattr(bones.get(n), "value", None)
                return f"{v:.2f} m" if v else "--"

            probe = "--"
            if r.get("disp_1280") is not None:
                probe = f"{r['disp_1280']:.1f} px  ->  {m(r['z_m'])}"
            elif r:
                probe = "no stereo match"
            return [
                ("Capture", f"{getattr(self.camera, 'measured_fps', 0.0):.1f} FPS"),
                ("Tracking", f"{self.track_fps:.1f} FPS  ({self.track_ms:.1f} ms)"),
                ("Stereo depth", f"{self.sgbm_ms:.1f} ms  |  {cov * 100:.0f}% valid" if cov is not None else "--"),
                ("Stable room", f"{int(np.count_nonzero(stable))} px" if stable is not None else "--"),
                ("Flat surfaces", f"{len(self.planes.planes)}" + ("" if self.flatten_planes else "  (off)")),
                ("Dancer", "tracked" if self.player is not None else "not tracked"),
                ("Tier", str(getattr(self.player, "calibration_tier", "none"))),
                ("Baseline Z", m(cal.stereo_baseline_z)),
                ("Torso Z", m(self.joint_z(J_SPINE))),
                ("Head Z", m(self.joint_z(J_HEAD))),
                ("Optics", f"f*B {STEREO_FB:.2f}  d0 {STEREO_D0_PX:+.1f}"),
                ("Eye", f"{self.eye} -> {self.stereo_eye() or 'none'}  |  rot {self.orientation}"),
                ("Vertical offset", f"{getattr(self.tracker.stereo_engine, 'vertical_offset_px', 0.0):+.2f} px"),
                ("Camera pitch", f"{cal.camera_pitch_deg:+.1f} deg"),
                ("Upper arm / forearm", f"{bone('upper_arm')} / {bone('forearm')}"),
                ("Shoulders", bone("shoulder_width")),
                ("Probe", probe),
            ]

    # ---------------------------------------------------------------- layout
    def _panel(self, name: str, pw: int, ph: int) -> np.ndarray:
        return {
            "rgb": self.panel_rgb, "depth": self.panel_depth, "3d": self.panel_3d,
            "radar": self.panel_radar, "telemetry": self.panel_telemetry,
        }[name](pw, ph)

    def render(self) -> np.ndarray:
        canvas = np.zeros((TAB_H + CANVAS_H, CANVAS_W, 3), np.uint8)
        self._draw_tabs(canvas)
        if self.tab == "overview":
            self.layout = [("rgb", 0, TAB_H, PANEL_W, PANEL_H), ("depth", PANEL_W, TAB_H, PANEL_W, PANEL_H),
                           ("radar", 0, TAB_H + PANEL_H, PANEL_W, PANEL_H),
                           ("telemetry", PANEL_W, TAB_H + PANEL_H, PANEL_W, PANEL_H)]
        else:
            self.layout = [(self.tab, 0, TAB_H, CANVAS_W, CANVAS_H)]
        for name, x, y, w, h in self.layout:
            canvas[y:y + h, x:x + w] = self._panel(name, w, h)
        if self.tab == "overview":
            cv2.line(canvas, (PANEL_W, TAB_H), (PANEL_W, TAB_H + CANVAS_H), (70, 70, 70), 1)
            cv2.line(canvas, (0, TAB_H + PANEL_H), (CANVAS_W, TAB_H + PANEL_H), (70, 70, 70), 1)
        return canvas

    def _draw_tabs(self, canvas: np.ndarray) -> None:
        canvas[:TAB_H] = (28, 28, 28)
        tw = CANVAS_W // len(TABS)
        for i, (key, label) in enumerate(TABS):
            x0 = i * tw
            if key == self.tab:
                canvas[:TAB_H, x0:x0 + tw] = (70, 52, 24)
                cv2.line(canvas, (x0, TAB_H - 3), (x0 + tw, TAB_H - 3), (255, 170, 40), 3)
            cv2.line(canvas, (x0, 6), (x0, TAB_H - 6), (60, 60, 60), 1)
            _text(canvas, label, (x0 + 14, 23), color=(255, 255, 255) if key == self.tab else (170, 170, 170),
                  scale=0.5)
        if self.frozen:
            _text(canvas, "FROZEN", (CANVAS_W - 80, 23), color=(60, 200, 255), scale=0.5)

    def step(self) -> Optional[np.ndarray]:
        """Single-thread loop (classic window and tests): read, compute, commit, render."""
        self.run_actions()
        if self.frozen:
            return self.render() if self.frame is not None else None
        got = self.read_camera()
        if got is None:
            return None
        self.commit(got[0], got[1], self.compute(*got))
        return self.render()

    def render_panel(self, name: str, w: int, h: int) -> Optional[np.ndarray]:
        """One view at w x h for the Qt window (None until the first frame)."""
        with self.lock:
            if self.frame is None:
                return None
            return self._panel(name, w, h)

    # ---------------------------------------------------------------- events
    def _hit(self, x: int, y: int) -> Optional[Tuple[str, int, int, int, int]]:
        for name, px, py, w, h in self.layout:
            if px <= x < px + w and py <= y < py + h:
                return name, x - px, y - py, w, h
        return None

    def on_mouse(self, event: int, x: int, y: int, flags: int = 0) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and y < TAB_H:
            self.set_tab(TABS[min(len(TABS) - 1, x // (CANVAS_W // len(TABS)))][0])
            return
        hit = self._hit(x, y)
        if event == cv2.EVENT_MOUSEWHEEL:
            if hit and hit[0] == "3d":
                self.view3d.zoom(1.0 if cv2.getMouseWheelDelta(flags) > 0 else -1.0)
            return
        if event == cv2.EVENT_LBUTTONDBLCLK and hit and hit[0] == "3d":
            self.view3d.reset()
            return
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            if hit and hit[0] == "3d":
                kind = "orbit" if event == cv2.EVENT_LBUTTONDOWN else "pan"
                self._drag = (kind, x, y)
            elif hit and event == cv2.EVENT_LBUTTONDOWN:
                self._probe_click(hit)
            return
        if event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            kind, lx, ly = self._drag
            if kind == "orbit":
                self.view3d.orbit(x - lx, y - ly)
            else:
                self.view3d.pan(x - lx, y - ly)
            self._drag = (kind, x, y)
            return
        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self._drag = None

    def on_click(self, x: int, y: int) -> None:
        self.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y)

    def _probe_click(self, hit: Tuple[str, int, int, int, int]) -> None:
        name, lx, ly, _w, _h = hit
        rect = self.panel_rects.get(name)
        if name not in ("rgb", "depth") or rect is None:
            return
        rx, ry, rw, rh = rect
        ix, iy = lx - rx, ly - ry
        if 0 <= ix < rw and 0 <= iy < rh:
            self.probe = (1.0 - ix / float(rw), iy / float(rh))   # panels are mirrored: back to raw x

    def set_tab(self, tab: str) -> None:
        if tab in {k for k, _ in TABS}:
            self.tab = tab
            self._drag = None

    def on_key(self, key: int) -> bool:
        """Returns False to quit."""
        k = key & 0xFF
        keys = [kk for kk, _ in TABS]
        if k in (ord("q"), ord("Q"), 27):
            return False
        if ord("1") <= k < ord("1") + len(TABS):
            self.set_tab(keys[k - ord("1")])
        elif k == 9:   # Tab
            self.set_tab(keys[(keys.index(self.tab) + 1) % len(keys)])
        elif k in (ord(" "), ord("p"), ord("P")):
            self.frozen = not self.frozen
        elif k in (ord("r"), ord("R")):
            self.set_hq(not self.hq)
        elif k in (ord("m"), ord("M")):
            self.show_mask = not self.show_mask
        elif k in (ord("t"), ord("T")):
            self.gray_by_depth = not self.gray_by_depth
        elif k in (ord("a"), ord("A")):
            self.cloud_memory = not self.cloud_memory
        elif k in (ord("w"), ord("W")):
            self.flatten_planes = not self.flatten_planes
        elif k in (ord("c"), ord("C")):
            self.recalibrate()
        elif k in (ord("o"), ord("O")):
            self.rotate()
        elif k in (ord("s"), ord("S")):
            print(f"[STUDIO] snapshot saved: {self.save_snapshot()}")
        return True

    # Actions shared by the classic window (called directly) and the Qt window (queued to the worker thread)
    def set_hq(self, hq: bool) -> None:
        self.hq = bool(hq)
        self.reset_memory()
        if self.frozen:
            self.refresh_depth()

    def refresh_depth(self) -> None:
        """Recomputes the depth of the frame on screen (used while frozen)."""
        st_eye = self.stereo_eye()
        if self.frame is None or self.secondary is None or st_eye is None or not self.depth_enabled:
            return
        disp, ms = compute_disparity(self.frame, self.secondary, st_eye, self.hq)
        with self.lock:
            self.disp, self.sgbm_ms = disp, ms
            self._update_depth_state()

    def recalibrate(self) -> None:
        self.tracker.recalibrate()
        self.reset_memory()

    def rotate(self) -> None:
        self.orientation = (self.orientation + 90) % 360
        self.camera.set_orientation(self.orientation)
        self.tracker.cfg["camera_orientation"] = self.orientation
        self.probe = None
        self.reset_memory()

    def save_snapshot(self) -> Path:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        stem = SNAPSHOT_DIR / time.strftime("studio_%Y%m%d_%H%M%S")
        if self.frame is not None:
            cv2.imwrite(str(stem) + "_rgb.png", self.frame)
            cv2.imwrite(str(stem) + "_3d.png", self.panel_3d(CANVAS_W, CANVAS_H))
        if self.secondary is not None:
            cv2.imwrite(str(stem) + "_mono.png", self.secondary)
        if self.disp is not None:
            z = disparity_to_z(self.disp)
            cv2.imwrite(str(stem) + "_depth.png", colorize_depth(z))
            cv2.imwrite(str(stem) + "_depth_mm.png", np.clip(z * 1000.0, 0, 65535).astype(np.uint16))
            pts, cols, _is_person = self.point_cloud()
            write_ply(Path(str(stem) + "_cloud.ply"), pts, cols)
        cal = self.slot().calibrator
        p = self.player
        meta = {
            "mode": self.mode, "eye": self.eye, "stereo_eye": self.stereo_eye(), "orientation": self.orientation,
            "sgbm": "hq" if self.hq else "fast", "flat_surfaces": len(self.planes.planes), "stereo_fb": STEREO_FB, "stereo_d0_px": STEREO_D0_PX,
            "stereo_coverage": self.stereo_coverage(),
            "vertical_offset_px": float(getattr(self.tracker.stereo_engine, "vertical_offset_px", 0.0)),
            "stereo_baseline_z": cal.stereo_baseline_z, "camera_pitch_deg": cal.camera_pitch_deg,
            "probe": self.probe_reading(),
            "view3d": {"yaw": self.view3d.yaw, "pitch": self.view3d.pitch, "dist": self.view3d.dist,
                       "target": self.view3d.target.tolist()},
            "kinect_joints": [list(map(float, j)) for j in (p.kinect_joints or [])] if p is not None else None,
            "pixel_joints": [list(map(float, j)) for j in (p.pixel_joints or [])] if p is not None else None,
        }
        Path(str(stem) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return stem

    def close(self) -> None:
        self._depth_pool.shutdown(wait=True)
        for fn in (getattr(self.camera, "release", None), getattr(self.tracker, "close", None)):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(f"[STUDIO] cleanup: {e}")


def load_app_settings() -> Dict[str, Any]:
    """The app's saved settings, read only (this tool never saves them)."""
    try:
        from sensor.config_manager import ConfigManager

        return dict(ConfigManager().config)
    except Exception:
        return {}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Skalitz Studio (PlayStation 4 Camera local dev viewer)")
    ap.add_argument("--camera", type=int, default=None, help="PS4 Camera device index (default: from app settings)")
    ap.add_argument("--eye", choices=("right", "left"), default=None, help="PS4 Camera primary eye")
    ap.add_argument("--orientation", type=int, choices=(0, 90, 180, 270), default=None)
    ap.add_argument("--tab", choices=[k for k, _ in TABS], default="overview", help="view to open on")
    ap.add_argument("--classic", action="store_true", help="plain OpenCV window instead of the Qt interface")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=0)
    return ap.parse_args(argv)


def resolve_source(args: argparse.Namespace, settings: Dict[str, Any]) -> Tuple[str, int, str, int]:
    """Always resolves to PlayStation 4 Camera, filling eye/orientation from the app settings."""
    index = int(args.camera) if getattr(args, "camera", None) is not None else int(settings.get("camera_index", 0) or 0)
    eye = getattr(args, "eye", None) or (
        str(settings.get("ps4_eye", "right")).lower() if settings.get("ps4_eye") in ("left", "right") else "right"
    )
    arg_orient = getattr(args, "orientation", None)
    orientation = arg_orient if arg_orient is not None else int(settings.get("camera_orientation", 0) or 0)
    return "pscam", index, eye, orientation % 360


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.classic:
        from skalitz_studio_qt import run_qt   # tools/ is on sys.path when this file runs as a script

        return run_qt(args)
    mode, index, eye, orientation = resolve_source(args, load_app_settings())
    print(f"[STUDIO] Skalitz Studio: {mode} camera {index}, eye {eye}, rotation {orientation}")
    app = StudioApp(mode, index, eye=eye, width=args.width, height=args.height, fps=args.fps,
                    orientation=orientation)
    app.set_tab(args.tab)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, lambda ev, x, y, flags, *_: app.on_mouse(ev, x, y, flags))
    last = None
    try:
        while True:
            canvas = app.step()
            if canvas is not None:
                last = canvas
            if last is not None:
                cv2.imshow(WINDOW, last)
            key = cv2.waitKey(1 if canvas is not None else 5)
            if key != -1 and not app.on_key(key):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        # Opened by SkalitzStudio.exe there is no console: leave the error where the launcher points to
        import traceback

        (Path(tempfile.gettempdir()) / "skalitz_studio_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
