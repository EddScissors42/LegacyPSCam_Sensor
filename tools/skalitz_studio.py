"""
Skalitz Studio — local development viewer for the Skalitz Tracking Engine (never packaged, never imported by the app).

Shows live how the PlayStation 4 Camera (or a webcam) sees the room: RGB with the SkalitzTracker skeleton and joint
depth, the stereo depth heatmap with click-to-probe, a top-down X x Z radar and stereo/kinematics telemetry.
It does not write to the game's shared memory and does not save the app configuration.

    Skalitz Studio.cmd                       (camera, eye and orientation from the app settings)
    py LegacyPSCam_Sensor/tools/skalitz_studio.py --mode pscam --camera 1
    py LegacyPSCam_Sensor/tools/skalitz_studio.py --mode webcam --camera 0

Depth uses the stereo calibration of skalitz/vision/stereo_matcher.py (CUH-ZEY2, 2026-12-20: f = 815 px,
B = 80.4 mm at 1280 px width, fixed offset d0 ~ 0): Z = f*B / (disparity - d0).
Keys: Q/Esc quit | Space/P freeze | R SGBM fast/hq | M silhouette | C recalibrate | O rotate 90 | S snapshot
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from skalitz.kinematics.landmarks import KINECT_CONNECTIONS  # noqa: E402
from skalitz.vision import stereo_matcher as _sm  # noqa: E402
from skalitz.vision.stereo_matcher import (  # noqa: E402
    NOMINAL_FOCAL_AT_1280,
    NOMINAL_REF_W,
    PS4_STEREO_BASELINE_M,
    StereoDepthEngine,
)

WINDOW = "Skalitz Studio"
PANEL_W, PANEL_H = 640, 400
Z_NEAR_M, Z_FAR_M = 0.70, 3.80
STEREO_FB = NOMINAL_FOCAL_AT_1280 * PS4_STEREO_BASELINE_M   # px*m at 1280 px width (calibrated: 65.53)
STEREO_D0_PX = 0.0   # fixed disparity offset between the two eye crops at 1280 px (measured ~0 on 2026-12-20)
PS4_HFOV_DEG = math.degrees(2.0 * math.atan(NOMINAL_REF_W * 0.5 / NOMINAL_FOCAL_AT_1280))   # ~76.3 deg
WEBCAM_HFOV_DEG = 62.0
SGBM_FAST = (160, 100, 32)   # width, height, numDisparities (same as StereoDepthEngine fast matcher)
SGBM_HQ = (320, 200, 48)
SNAPSHOT_DIR = Path(tempfile.gettempdir()) / "lpscam_studio_snapshots"

# Kinect v1 20-joint indices (skalitz/kinematics/landmarks.py KINECT_CONNECTIONS)
J_HIP_C, J_SPINE, J_SH_C, J_HEAD = 0, 1, 2, 3
J_SH_L, J_WRIST_L, J_SH_R, J_WRIST_R = 4, 6, 8, 10

# The eye-order fix (geometric_stereo_eye) lives on the wip/stereo-eye-order branch until it is merged.
ENGINE_HAS_EYE_FIX = hasattr(_sm, "geometric_stereo_eye")


def geometric_stereo_eye(eye_label: str, orientation: int = 0) -> Optional[str]:
    """Place of the PS4 Camera eye in the stereo pair ("left" = left camera of the pair); None at 90/270 degrees."""
    fn = getattr(_sm, "geometric_stereo_eye", None)
    if fn is not None:
        return fn(eye_label, orientation)
    # Same mapping as the branch: the camera's "right" eye is the left camera of the pair, 180 degrees swaps them
    rot = int(orientation or 0) % 360
    if rot in (90, 270):
        return None
    is_left = str(eye_label or "right").strip().lower() != "left"
    if rot == 180:
        is_left = not is_left
    return "left" if is_left else "right"


def _sgbm_full_width(matcher, num_disparities: int, mono_l: np.ndarray, mono_r: np.ndarray) -> np.ndarray:
    fn = getattr(StereoDepthEngine, "_sgbm_full_width", None)
    if fn is not None:
        return fn(matcher, num_disparities, mono_l, mono_r)
    n = int(num_disparities)
    pad_l = cv2.copyMakeBorder(mono_l, 0, 0, n, 0, cv2.BORDER_CONSTANT, value=0)
    pad_r = cv2.copyMakeBorder(mono_r, 0, 0, n, 0, cv2.BORDER_CONSTANT, value=0)
    return matcher.compute(pad_l, pad_r)[:, n:]


def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def compute_disparity(
    primary: np.ndarray, secondary: np.ndarray, stereo_eye: str, hq: bool, engine: StereoDepthEngine
) -> Tuple[np.ndarray, float]:
    """
    Dense SGBM disparity aligned to the PRIMARY image, in pixels at 1280 px width (<= 0 = no match).
    When the primary eye is the right camera of the pair, both images are flipped so the matcher still sees a
    left/right pair, and the result is flipped back onto the primary image.
    """
    w_s, h_s, ndisp = SGBM_HQ if hq else SGBM_FAST
    matcher = engine._get_sgbm() if hq else engine._get_sgbm_fast()
    pm = cv2.resize(_to_gray(primary), (w_s, h_s), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(_to_gray(secondary), (w_s, h_s), interpolation=cv2.INTER_AREA)
    t0 = time.perf_counter()
    if stereo_eye == "left":
        disp16 = _sgbm_full_width(matcher, ndisp, pm, sm)
    else:
        disp16 = cv2.flip(_sgbm_full_width(matcher, ndisp, cv2.flip(pm, 1), cv2.flip(sm, 1)), 1)
    ms = (time.perf_counter() - t0) * 1000.0
    disp = disp16.astype(np.float32) / 16.0
    disp[disp <= 0.0] = 0.0
    return disp * (NOMINAL_REF_W / float(w_s)), ms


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
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _conf_color(conf: float) -> Tuple[int, int, int]:
    if conf >= 0.7:
        return (80, 220, 80)
    if conf >= 0.4:
        return (40, 200, 230)
    return (60, 60, 230)


class StudioApp:
    """Owns the camera and tracker; `step()` returns the 1280x800 canvas for the current frame."""

    def __init__(self, mode: str, camera_index: int, eye: str = "right", width: int = 0, height: int = 0,
                 fps: int = 0, camera=None, tracker=None, orientation: int = 0):
        self.mode = mode
        self.is_pscam = mode == "pscam"
        self.eye = eye
        self.orientation = int(orientation) % 360
        self.frozen = False
        self.hq = False
        self.show_mask = False
        self.probe: Optional[Tuple[float, float]] = None   # normalized point in the RAW primary frame
        self.panel_rects: Dict[int, Tuple[int, int, int, int]] = {}
        self.cfg = self._load_cfg()
        self.cfg["camera_orientation"] = self.orientation
        self.depth_engine = StereoDepthEngine()

        if camera is None:
            from sensor.camera_capture import LatestFrameCamera

            w = width or (640 if self.is_pscam else 640)
            h = height or (400 if self.is_pscam else 480)
            f = fps or (60 if self.is_pscam else 30)
            camera = LatestFrameCamera(
                camera_index=camera_index, target_w=w, target_h=h, target_fps=f, is_pscam=self.is_pscam,
                orientation=self.orientation, ps4_eye=eye,
                anti_motion_blur=bool(self.cfg.get("anti_motion_blur_enabled", True)),
                shutter_exposure_ev=int(self.cfg.get("shutter_exposure_ev", -7)),
            )
        self.camera = camera
        if tracker is None:
            from skalitz.engine.tracker import SkalitzTracker

            tracker = SkalitzTracker(cfg=self.cfg, max_players=1,
                                     target_height_m=float(self.cfg.get("target_height_m", 1.75)))
            tracker.stereo_mode = "sparse_metric" if self.is_pscam else "disabled"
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

    def grab(self) -> bool:
        if self.frozen:
            return self.frame is not None
        if self.is_pscam and hasattr(self.camera, "read_synced"):
            ret, frame, secondary, _fps = self.camera.read_synced(only_new=True)
        else:
            ret, frame, _fps = self.camera.read(only_new=True)
            secondary = None
        if not ret or frame is None:
            return False
        self.frame, self.secondary = frame, secondary
        return True

    def process(self) -> None:
        if self.frozen or self.frame is None:
            return
        t0 = time.perf_counter()
        kwargs = {}
        if self.is_pscam and self.secondary is not None:
            kwargs = {"frame_left": self.secondary, "primary_eye": self.eye}
        multi = self.tracker.process_frame_multi(self.frame, **kwargs)
        self.player = multi.primary_player
        now = time.perf_counter()
        self.track_ms = (now - t0) * 1000.0
        if self._last_track_ts is not None:
            inst = 1.0 / max(1e-4, now - self._last_track_ts)
            self.track_fps = inst if self.track_fps <= 0 else 0.9 * self.track_fps + 0.1 * inst
        self._last_track_ts = now

        st_eye = self.stereo_eye()
        if self.is_pscam and self.secondary is not None and st_eye is not None:
            self.disp, self.sgbm_ms = compute_disparity(self.frame, self.secondary, st_eye, self.hq, self.depth_engine)
        else:
            self.disp = None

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
                f_px = NOMINAL_FOCAL_AT_1280 * w / float(NOMINAL_REF_W)
                out["x_m"] = (w * 0.5 - nx * w) * z / f_px   # Kinect convention: +X = left of the raw image
        return out

    def stereo_coverage(self) -> Optional[float]:
        if self.disp is None:
            return None
        return float(np.count_nonzero(self.disp > 0.0)) / float(self.disp.size)

    # ---------------------------------------------------------------- panels
    def panel_rgb(self) -> np.ndarray:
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
        panel, rect = fit_into(view, PANEL_W, PANEL_H)
        self.panel_rects[1] = rect
        x0, y0, rw, rh = rect
        sx, sy = rw / float(w), rh / float(h)

        def to_panel(px: float, py: float) -> Tuple[int, int]:
            return int(x0 + (w - 1 - px) * sx), int(y0 + py * sy)

        if p is not None and p.pixel_joints:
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
                            color = (80, 255, 80)   # hand clearly in front of the shoulder (punch)
                    _text(panel, s, (px + 6, py + 14), color=color, scale=0.4)
        else:
            _text(panel, "no dancer tracked", (12, PANEL_H - 14), color=(60, 180, 255))
        self._draw_probe_mark(panel, 1, w, h)
        _text(panel, "RGB + skeleton (mirrored view)" + ("  [mask]" if self.show_mask else ""), (10, 20))
        return panel

    def panel_depth(self) -> np.ndarray:
        if self.disp is None:
            p = self.player
            mask = None
            if p is not None and p.body_mask is not None:
                mask = cv2.applyColorMap(p.body_mask, cv2.COLORMAP_BONE)
            src = cv2.flip(mask, 1) if mask is not None else np.zeros((240, 320, 3), np.uint8)
            panel, rect = fit_into(src, PANEL_W, PANEL_H, interp=cv2.INTER_NEAREST)
            self.panel_rects[2] = rect
            if not self.is_pscam:
                msg = "Monocular (no stereo depth) - player mask"
            elif self.stereo_eye() is None:
                msg = "No stereo pair at 90/270 degrees (lenses stacked)"
            else:
                msg = "Waiting for the stereo pair..."
            _text(panel, msg, (10, 20), color=(60, 200, 255))
            return panel
        z = disparity_to_z(self.disp)
        heat = cv2.flip(colorize_depth(z), 1)
        panel, rect = fit_into(heat, PANEL_W - 60, PANEL_H, interp=cv2.INTER_NEAREST)
        full = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
        full[:, :PANEL_W - 60] = panel
        self.panel_rects[2] = rect
        self._draw_legend(full)
        h, w = self.frame.shape[:2]
        self._draw_probe_mark(full, 2, w, h)
        cov = self.stereo_coverage() or 0.0
        _text(full, f"Stereo depth SGBM {'hq 320x200' if self.hq else 'fast 160x100'} | valid {cov * 100:.0f}%",
              (10, 20))
        return full

    def _draw_legend(self, panel: np.ndarray) -> None:
        x0, x1, top, bot = PANEL_W - 46, PANEL_W - 30, 40, PANEL_H - 30
        for y in range(top, bot):
            zz = 0.8 + (3.5 - 0.8) * (y - top) / float(bot - top)
            norm = (zz - Z_NEAR_M) / (Z_FAR_M - Z_NEAR_M)
            c = cv2.applyColorMap(np.array([[int(255 * (1 - norm))]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
            cv2.line(panel, (x0, y), (x1, y), tuple(int(v) for v in c), 1)
        for zz in (0.8, 1.5, 2.0, 2.5, 3.0, 3.5):
            y = int(top + (zz - 0.8) / (3.5 - 0.8) * (bot - top))
            _text(panel, f"{zz:.1f}", (x1 + 2, y + 4), scale=0.35)

    def _draw_probe_mark(self, panel: np.ndarray, which: int, w: int, h: int) -> None:
        if self.probe is None or which not in self.panel_rects:
            return
        x0, y0, rw, rh = self.panel_rects[which]
        px = int(x0 + (1.0 - self.probe[0]) * rw)
        py = int(y0 + self.probe[1] * rh)
        cv2.drawMarker(panel, (px, py), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        r = self.probe_reading()
        if r.get("z_m") is not None:
            _text(panel, f"{r['z_m']:.2f}m", (px + 8, py - 8), color=(255, 120, 255))

    def panel_radar(self) -> np.ndarray:
        panel = np.full((PANEL_H, PANEL_W, 3), 18, np.uint8)
        scale = (PANEL_H - 30) / 4.0              # px per metre (Z 0..4 m)
        cx, cy = PANEL_W // 2, PANEL_H - 12

        def to_px(x_m: float, z_m: float) -> Tuple[int, int]:
            return int(cx + x_m * scale), int(cy - z_m * scale)

        for v in np.arange(0.5, 4.01, 0.5):
            y = to_px(0, v)[1]
            cv2.line(panel, (0, y), (PANEL_W, y), (45, 45, 45), 1)
            _text(panel, f"{v:.1f}", (4, y - 2), color=(130, 130, 130), scale=0.35)
        for v in np.arange(-2.0, 2.01, 0.5):
            x = to_px(v, 0)[0]
            cv2.line(panel, (x, 0), (x, cy), (45, 45, 45), 1)
        half = math.radians((PS4_HFOV_DEG if self.is_pscam else WEBCAM_HFOV_DEG) * 0.5)
        for sgn in (-1, 1):
            cv2.line(panel, (cx, cy), to_px(sgn * 4.0 * math.tan(half), 4.0), (90, 90, 90), 1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 5, (220, 220, 220), -1)

        base_z = getattr(self.slot().calibrator, "stereo_baseline_z", None)
        if base_z:
            y = to_px(0, float(base_z))[1]
            for x in range(0, PANEL_W, 14):
                cv2.line(panel, (x, y), (x + 7, y), (200, 200, 60), 1)
            _text(panel, f"baseline Z {float(base_z):.2f}m", (PANEL_W - 170, y - 4), color=(200, 200, 60), scale=0.4)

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

    def panel_telemetry(self) -> np.ndarray:
        panel = np.full((PANEL_H, PANEL_W, 3), 12, np.uint8)
        if self.secondary is not None:
            mini, _ = fit_into(cv2.flip(self.secondary, 1), 200, 125)
            panel[8:133, PANEL_W - 208:PANEL_W - 8] = mini
            _text(panel, "secondary eye", (PANEL_W - 204, 146), scale=0.35)
        slot = self.slot()
        cal = slot.calibrator
        eng = self.tracker.stereo_engine
        cov = self.stereo_coverage()
        stereo_joints = None
        if self.player is not None and self.player.kinect_joints and self.disp is not None:
            stereo_joints = 0
            for (px, py, conf) in (self.player.pixel_joints or []):
                if conf > 0.05:
                    h, w = self.frame.shape[:2]
                    d, _z = probe_patch(self.disp, px / max(1, w - 1), py / max(1, h - 1), half=1)
                    stereo_joints += int(d is not None)
        bones = getattr(slot.body_cache, "_bones", {})

        def bone(n: str) -> str:
            v = getattr(bones.get(n), "value", None)
            return f"{v:.2f}" if v else "--"

        fmt = (lambda v, u="m": f"{v:.2f}{u}" if isinstance(v, (int, float)) and v else "--")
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
            "  engine eye-order fix: " + ("yes" if ENGINE_HAS_EYE_FIX else "NOT merged (tracker joint Z unreliable)"),
            f"Room pitch {cal.camera_pitch_deg:+.1f} deg | floor_y {fmt(slot.body_cache.floor_y_norm, '')} | "
            f"tier {getattr(self.player, 'calibration_tier', 'none')}",
            f"Body upper_arm {bone('upper_arm')} | forearm {bone('forearm')} | shoulders {bone('shoulder_width')}",
            "Probe " + (f"px {r['pixel']} | disp {r['disp_1280']:.1f} px | Z {r['z_m']:.2f} m"
                        if r.get("disp_1280") is not None else (f"px {r['pixel']} | no stereo match" if r else "--")),
            "",
            "Q quit  Space freeze  R sgbm  M mask  C recal  O rotate  S snapshot"
            + ("   [FROZEN]" if self.frozen else ""),
        ]
        y = 168
        for s in lines:
            _text(panel, s, (10, y), scale=0.43)
            y += 21
        return panel

    def render(self) -> np.ndarray:
        canvas = np.zeros((PANEL_H * 2, PANEL_W * 2, 3), np.uint8)
        canvas[:PANEL_H, :PANEL_W] = self.panel_rgb()
        canvas[:PANEL_H, PANEL_W:] = self.panel_depth()
        canvas[PANEL_H:, :PANEL_W] = self.panel_radar()
        canvas[PANEL_H:, PANEL_W:] = self.panel_telemetry()
        cv2.line(canvas, (PANEL_W, 0), (PANEL_W, PANEL_H * 2), (70, 70, 70), 1)
        cv2.line(canvas, (0, PANEL_H), (PANEL_W * 2, PANEL_H), (70, 70, 70), 1)
        return canvas

    def step(self) -> Optional[np.ndarray]:
        if not self.grab():
            return None
        self.process()
        return self.render()

    # ---------------------------------------------------------------- events
    def on_click(self, x: int, y: int) -> None:
        for which, ox, oy in ((1, 0, 0), (2, PANEL_W, 0)):
            rect = self.panel_rects.get(which)
            if rect is None:
                continue
            rx, ry, rw, rh = rect
            lx, ly = x - ox - rx, y - oy - ry
            if 0 <= lx < rw and 0 <= ly < rh:
                self.probe = (1.0 - lx / float(rw), ly / float(rh))   # panels are mirrored: back to raw x
                return

    def on_key(self, key: int) -> bool:
        """Returns False to quit."""
        k = key & 0xFF
        if k in (ord("q"), ord("Q"), 27):
            return False
        if k in (ord(" "), ord("p"), ord("P")):
            self.frozen = not self.frozen
        elif k in (ord("r"), ord("R")):
            self.hq = not self.hq
            if self.frozen and self.frame is not None and self.secondary is not None and self.stereo_eye():
                self.disp, self.sgbm_ms = compute_disparity(self.frame, self.secondary, self.stereo_eye(),
                                                            self.hq, self.depth_engine)
        elif k in (ord("m"), ord("M")):
            self.show_mask = not self.show_mask
        elif k in (ord("c"), ord("C")):
            self.tracker.recalibrate()
        elif k in (ord("o"), ord("O")):
            self.orientation = (self.orientation + 90) % 360
            self.camera.set_orientation(self.orientation)
            self.tracker.cfg["camera_orientation"] = self.orientation
            self.probe = None
        elif k in (ord("s"), ord("S")):
            print(f"[STUDIO] snapshot saved: {self.save_snapshot()}")
        return True

    def save_snapshot(self) -> Path:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        stem = SNAPSHOT_DIR / time.strftime("studio_%Y%m%d_%H%M%S")
        if self.frame is not None:
            cv2.imwrite(str(stem) + "_rgb.png", self.frame)
        if self.secondary is not None:
            cv2.imwrite(str(stem) + "_mono.png", self.secondary)
        if self.disp is not None:
            z = disparity_to_z(self.disp)
            cv2.imwrite(str(stem) + "_depth.png", colorize_depth(z))
            cv2.imwrite(str(stem) + "_depth_mm.png", np.clip(z * 1000.0, 0, 65535).astype(np.uint16))
        cal = self.slot().calibrator
        p = self.player
        meta = {
            "mode": self.mode, "eye": self.eye, "stereo_eye": self.stereo_eye(), "orientation": self.orientation,
            "sgbm": "hq" if self.hq else "fast", "stereo_fb": STEREO_FB, "stereo_d0_px": STEREO_D0_PX,
            "engine_eye_fix": ENGINE_HAS_EYE_FIX, "stereo_coverage": self.stereo_coverage(),
            "vertical_offset_px": float(getattr(self.tracker.stereo_engine, "vertical_offset_px", 0.0)),
            "stereo_baseline_z": cal.stereo_baseline_z, "camera_pitch_deg": cal.camera_pitch_deg,
            "probe": self.probe_reading(),
            "kinect_joints": [list(map(float, j)) for j in (p.kinect_joints or [])] if p is not None else None,
            "pixel_joints": [list(map(float, j)) for j in (p.pixel_joints or [])] if p is not None else None,
        }
        Path(str(stem) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return stem

    def close(self) -> None:
        for fn in (getattr(self.camera, "release", None), getattr(self.tracker, "close", None),
                   getattr(self.depth_engine, "close", None)):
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
    ap = argparse.ArgumentParser(description="Skalitz Studio (local dev viewer)")
    ap.add_argument("--mode", choices=("pscam", "webcam"), default=None, help="default: the app's camera mode")
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: the app's camera)")
    ap.add_argument("--eye", choices=("right", "left"), default=None, help="PS4 Camera primary eye")
    ap.add_argument("--orientation", type=int, choices=(0, 90, 180, 270), default=None)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=0)
    return ap.parse_args(argv)


def resolve_source(args: argparse.Namespace, settings: Dict[str, Any]) -> Tuple[str, int, str, int]:
    """Fills what the command line left out from the app settings (phone and controller modes -> webcam)."""
    mode = args.mode or ("pscam" if str(settings.get("camera_mode", "pscam")) == "pscam" else "webcam")
    if args.camera is not None:
        index = args.camera
    elif mode == "webcam":
        index = int(settings.get("webcam_index", settings.get("camera_index", 0)) or 0)
    else:
        index = int(settings.get("camera_index", 0) or 0)
    eye = args.eye or (str(settings.get("ps4_eye", "right")).lower() if settings.get("ps4_eye") in ("left", "right")
                       else "right")
    orientation = args.orientation if args.orientation is not None else int(settings.get("camera_orientation", 0) or 0)
    return mode, index, eye, orientation % 360


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    mode, index, eye, orientation = resolve_source(args, load_app_settings())
    print(f"[STUDIO] Skalitz Studio: {mode} camera {index}, eye {eye}, rotation {orientation}")
    app = StudioApp(mode, index, eye=eye, width=args.width, height=args.height, fps=args.fps,
                    orientation=orientation)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, PANEL_W * 2, PANEL_H * 2)
    cv2.setMouseCallback(WINDOW, lambda ev, x, y, *_: app.on_click(x, y) if ev == cv2.EVENT_LBUTTONDOWN else None)
    last = None
    try:
        while True:
            canvas = app.step()
            if canvas is not None:
                last = canvas
            elif app.frozen and app.frame is not None:
                last = app.render()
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
    raise SystemExit(main())
