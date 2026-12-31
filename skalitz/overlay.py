"""
Tracking HUD, Player Silhouette & Skeleton Visualizer for Legacy PSCam Sensor.
Features:
- Modern PlayStation / Just Dance floating "Glass Pills" with rounded corners.
- Kinect Studio look: the camera image as a dark grey room, the player as a flat light grey cutout, thin green bones
  and small white joints. Orange = the game reads the joint as Inferred, missing = NotTracked.
- Radial Progress Ring for arm-raised gesture ([ENTER]) centered directly on the dancer's hand.
- 3 HUD display tiers: Full HUD (0), Minimalist Clean Dance (1), and Immersive Mirror (2).
- With 2+ players each silhouette is outlined in its player color (P1 blue, P2 orange, P3 green, P4 magenta).
"""
import time
import math
import cv2
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from skalitz.kinematics.pose_filters import KINECT_CONNECTIONS
from skalitz.kinematics.landmarks import HEAD, JOINT_COUNT
from skalitz.kinematics.energy_meter import ARTICULATION_NAMES, ArticulationEnergyMeter

# TrackingState the game gets for a joint, from its published confidence (confToTrackingState in legacy20.cpp)
TRACKED_MIN_CONF = 0.38
INFERRED_MIN_CONF = 0.15

# Kinect Studio look (BGR)
COLOR_BONE_TRACKED = (96, 165, 20)     # Green: both ends seen
COLOR_BONE_INFERRED = (20, 150, 245)   # Orange: at least one end guessed
COLOR_JOINT_TRACKED = (255, 255, 255)
COLOR_PLAYER_GREY = (182, 182, 182)
COLOR_PLAYER_EDGE = (34, 34, 34)
ROOM_GREY_GAIN = 0.42                  # brightness of the camera image behind the player

# Color Palette (BGR) — Player 1 (Refined Azure Blue) & Player 2 (Warm Amber Coral)
COLOR_P1_SILHOUETTE = (255, 150, 30)   # Vibrant Blue (#1E96FF)
COLOR_P1_LEFT = (248, 146, 36)         # Clean Cobalt
COLOR_P1_RIGHT = (255, 198, 72)        # Luminous Cyan-Azure
COLOR_P1_HAND_L = (255, 236, 165)      # Ice Blue Core
COLOR_P1_HAND_R = (255, 222, 125)      # Glowing Azure Core

COLOR_P2_SILHOUETTE = (95, 185, 255)   # Light Orange (#FFB95F)

COLOR_P3_SILHOUETTE = (110, 230, 120)  # Vibrant Emerald Mint (#78E66E)

COLOR_P4_SILHOUETTE = (230, 95, 255)   # Neon Magenta-Violet (#FF5FE6)

PLAYER_PALETTES = {
    0: {
        "label": "P1",
        "silhouette": COLOR_P1_SILHOUETTE,
    },
    1: {
        "label": "P2",
        "silhouette": COLOR_P2_SILHOUETTE,
    },
    2: {
        "label": "P3",
        "silhouette": COLOR_P3_SILHOUETTE,
    },
    3: {
        "label": "P4",
        "silhouette": COLOR_P4_SILHOUETTE,
    },
}

# General UI Colors (BGR)
COLOR_GLASS_BG = (18, 20, 26)         # Deep Obsidian Glass
COLOR_CANVAS_BG = (14, 16, 22)        # PlayStation Studio Matte Slate (for letterbox/pillarbox)
COLOR_GLASS_BORDER = (60, 70, 85)     # Frosted Outline
COLOR_TEXT_WHITE = (255, 255, 255)
COLOR_TEXT_DIM = (185, 190, 200)      # Soft Silver
COLOR_STATUS_OK = (80, 220, 110)      # Neon Emerald (#10B981)
COLOR_STATUS_WAIT = (40, 170, 250)    # Warm Amber Gold
COLOR_NEON_CYAN = (245, 225, 30)      # Vibrant Cyan

# Default resolution-independent HD preview canvas (16:9) decoupled from camera stream quality/aspect
DEFAULT_UI_CANVAS_W = 1120
DEFAULT_UI_CANVAS_H = 630


def compute_ui_canvas_size(
    win_w: int,
    win_h: int,
    default_w: int = DEFAULT_UI_CANVAS_W,
    default_h: int = DEFAULT_UI_CANVAS_H,
    min_w: int = 720,
    min_h: int = 480,
    max_side: int = 1280,
) -> Tuple[int, int]:
    """
    Computes a crisp, resolution-independent UI canvas size matching the current window's
    exact client aspect ratio so OpenCV's cv2.imshow never stretches text, HUD pills, or video.
    Falls back to (default_w, default_h) before the window rect is available.
    """
    if win_w <= 64 or win_h <= 64:
        return default_w, default_h

    w = float(win_w)
    h = float(win_h)
    # Clamp extreme degenerate window ratios while preserving normal desktop/portrait resizing
    aspect = max(0.45, min(2.60, w / h))

    # Scale up if the window is small so HUD text always renders sharply, then cap max_side for 60 FPS CPU
    if w < min_w and h < min_h:
        scale = max(min_w / w, min_h / h)
        w *= scale
        h *= scale
    elif w < min_w:
        scale = min_w / w
        w *= scale
        h *= scale
    elif h < min_h:
        scale = min_h / h
        w *= scale
        h *= scale

    # Enforce aspect ratio cleanly and cap longest dimension to max_side
    if w >= h:
        cw = min(float(max_side), w)
        ch = cw / aspect
        if ch > max_side:
            ch = float(max_side)
            cw = ch * aspect
    else:
        ch = min(float(max_side), h)
        cw = ch * aspect
        if cw > max_side:
            cw = float(max_side)
            ch = cw / aspect

    # Round to even dimensions for SIMD-friendly cv2 operations
    out_w = max(320, (int(round(cw)) // 2) * 2)
    out_h = max(240, (int(round(ch)) // 2) * 2)
    return out_w, out_h


def compute_letterbox_rect(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> Tuple[int, int, int, int]:
    """
    Fits a camera frame (src_w x src_h) inside an independent UI canvas (dst_w x dst_h)
    strictly preserving the original camera aspect ratio (letterbox/pillarbox centered).
    Returns (vx, vy, vw, vh).
    """
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    dw = max(1, int(dst_w))
    dh = max(1, int(dst_h))

    scale = min(dw / float(sw), dh / float(sh))
    vw = max(2, min(dw, int(round(sw * scale))))
    vh = max(2, min(dh, int(round(sh * scale))))
    vx = (dw - vw) // 2
    vy = (dh - vh) // 2
    return vx, vy, vw, vh


_PILL_MASK_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}
_PILL_MASK_CACHE_MAX = 64


def _get_rounded_pill_mask(rw: int, rh: int, r: int) -> np.ndarray:
    """Returns a cached 8-bit rounded-rectangle mask for (rw, rh, r) to avoid per-frame allocations."""
    key = (rw, rh, r)
    mask = _PILL_MASK_CACHE.get(key)
    if mask is not None:
        return mask
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (rw - r, rh), 255, -1)
    cv2.rectangle(mask, (0, r), (rw, rh - r), 255, -1)
    cv2.circle(mask, (r, r), r, 255, -1)
    cv2.circle(mask, (rw - r, r), r, 255, -1)
    cv2.circle(mask, (r, rh - r), r, 255, -1)
    cv2.circle(mask, (rw - r, rh - r), r, 255, -1)
    if len(_PILL_MASK_CACHE) >= _PILL_MASK_CACHE_MAX:
        _PILL_MASK_CACHE.pop(next(iter(_PILL_MASK_CACHE)))
    _PILL_MASK_CACHE[key] = mask
    return mask


def draw_rounded_glass_pill(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    radius: int = 10,
    bg_color: Tuple[int, int, int] = COLOR_GLASS_BG,
    alpha: float = 0.74,
    border_color: Optional[Tuple[int, int, int]] = COLOR_GLASS_BORDER,
    border_thickness: int = 1,
) -> None:
    """Renders a hardware-accelerated rounded glass pill with semi-transparent background."""
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return

    roi = frame[y0:y1, x0:x1]
    r = min(radius, rw // 2, rh // 2)

    mask = _get_rounded_pill_mask(rw, rh, r)
    bg = np.empty((rh, rw, 3), dtype=np.uint8)
    bg[:] = bg_color
    blended = cv2.addWeighted(bg, alpha, roi, 1.0 - alpha, 0)
    cv2.copyTo(blended, mask, roi)

    if border_color:
        cv2.line(roi, (r, 0), (rw - r, 0), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (r, rh - 1), (rw - r, rh - 1), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (0, r), (0, rh - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (rw - 1, r), (rw - 1, rh - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (r, r), (r, r), 180, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (rw - r, r), (r, r), 270, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (rw - r, rh - r), (r, r), 0, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (r, rh - r), (r, r), 90, 0, 90, border_color, border_thickness, cv2.LINE_AA)


def hook_problem_text(code: Any) -> str:
    """Short advice for the error code of the game hook; "" when there is none or it may pass while the game boots."""
    code = str(code or "")
    if code in ("ACCESS_DENIED", "ACCESS_DENIED_ARCH"):
        return "Run as Administrator!"
    if code == "ACCESS_DENIED_ADMIN":
        return "Blocked by AV/AntiCheat!"
    if any(k in code for k in ("MISSING", "LOADLIB", "REMOTE_THREAD", "PROXY_NOT_LOADED")):
        return "Check Antivirus/AV!"
    if any(k in code for k in ("OPEN_PROC_FAIL", "IAT_PATCH_FAIL", "NO_EXPORTS", "HOOK_EXCEPTION")):
        return "Could not attach (see log)"
    return ""


class TrackingOverlay:
    """Modern PlayStation & Just Dance visual overlay engine."""

    def __init__(self, show_hud: bool = True):
        self.show_hud = show_hud
        self.hud_mode = 0 if show_hud else 2  # 0: Full HUD, 1: Minimalist, 2: Off
        self.pip_mode = False
        self.debug_overlay = False
        self._warned_silhouette_err = False
        self._last_mode_switch_time = 0.0
        self._mode_switch_text = ""
        # Live 8-articulation EnergyFactor & right-hand force telemetry state for [D] debug overlay
        self._energy_meter = ArticulationEnergyMeter()
        self._dbg_ef_snapshot = self._energy_meter.snapshot
        self._dbg_prev_hr = None
        self._dbg_prev_vr = None
        self._dbg_prev_t = None
        self._dbg_speed_ema = 0.0
        self._dbg_energy_ema = 0.0
        self._dbg_accel_g_ema = 0.0
        self._dbg_filtered_vr = None
        self._p_mask_buf: Optional[np.ndarray] = None
        self._sil_tinted_buf: Optional[np.ndarray] = None
        self._sil_blended_buf: Optional[np.ndarray] = None

    def toggle_debug(self) -> bool:
        """Toggles the spatial debug overlay ([D] key: floor grid, top-down X/Z radar, body cache)."""
        self.debug_overlay = not self.debug_overlay
        self._mode_switch_text = "DEBUG OVERLAY: ON ([D])" if self.debug_overlay else "DEBUG OVERLAY: OFF"
        self._last_mode_switch_time = time.time()
        return self.debug_overlay

    def toggle_pip(self) -> bool:
        """Toggles Picture-in-Picture (PiP) mode (compact always-on-top window without HUD pills)."""
        self.pip_mode = not self.pip_mode
        return self.pip_mode

    def toggle_hud(self) -> bool:
        """Cycles between Full HUD -> Minimalist Clean -> Off -> Full HUD."""
        self.hud_mode = (self.hud_mode + 1) % 3
        self.show_hud = (self.hud_mode < 2)

        mode_names = {
            0: "HUD: Full (All Metrics)",
            1: "HUD: Minimal (Clean Dance)",
            2: "HUD: Off (Immersive Mirror)",
        }
        self._mode_switch_text = mode_names.get(self.hud_mode, "")
        self._last_mode_switch_time = time.time()
        return self.show_hud

    def set_hud_mode(self, mode: int) -> None:
        """Explicitly set HUD mode (0: Full, 1: Minimalist, 2: Off)."""
        self.hud_mode = max(0, min(2, int(mode)))
        self.show_hud = (self.hud_mode < 2)

    def compose_video_on_canvas(
        self,
        video_bgr: np.ndarray,
        canvas_w: int,
        canvas_h: int,
        players_px: Optional[List[Optional[List[Tuple[float, float, float]]]]] = None,
        src_size: Optional[Tuple[int, int]] = None,
        gesture_info: Optional[Dict[str, Any]] = None,
        gesture_src_size: Optional[Tuple[int, int]] = None,
        canvas_buf: Optional[np.ndarray] = None,
    ) -> Tuple[
        np.ndarray,
        Tuple[int, int, int, int],
        List[Optional[List[Tuple[int, int, float]]]],
        Optional[Dict[str, Any]],
    ]:
        """
        Decouples tracking UI rendering from camera resolution and orientation.
        Composites `video_bgr` centered inside an independent HD canvas (`canvas_w x canvas_h`)
        with strict aspect-ratio preservation (letterbox/pillarbox), and projects 2D skeleton
        joints and gesture hand coordinates 1:1 onto the fitted video sub-rectangle.
        """
        vh_in, vw_in = video_bgr.shape[:2]
        cw = max(320, int(canvas_w))
        ch = max(240, int(canvas_h))
        vx, vy, vw, vh = compute_letterbox_rect(vw_in, vh_in, cw, ch)

        if canvas_buf is not None and canvas_buf.shape == (ch, cw, 3) and canvas_buf.dtype == np.uint8:
            canvas = canvas_buf
        else:
            canvas = np.empty((ch, cw, 3), dtype=np.uint8)

        # Fill only letterbox/pillarbox margins when video covers the interior cleanly
        if vx > 0 or vy > 0 or vw < cw or vh < ch:
            canvas[:] = COLOR_CANVAS_BG

        roi = canvas[vy : vy + vh, vx : vx + vw]
        if vw == vw_in and vh == vh_in:
            np.copyto(roi, video_bgr)
        else:
            interp = cv2.INTER_AREA if (vw < vw_in and vh < vh_in) else cv2.INTER_LINEAR
            cv2.resize(video_bgr, (vw, vh), dst=roi, interpolation=interp)

        # Subtle matte frame outline when letterboxed/pillarboxed
        if vx > 0 or vy > 0:
            cv2.rectangle(canvas, (vx, vy), (vx + vw - 1, vy + vh - 1), (42, 48, 60), 1)

        # Project 2D skeleton joints from `src_size` (or `video_bgr` size) onto the canvas
        ref_w, ref_h = src_size if src_size is not None else (vw_in, vh_in)
        sx = vw / float(max(1, ref_w))
        sy = vh / float(max(1, ref_h))
        mapped_players: List[Optional[List[Tuple[int, int, float]]]] = []
        if players_px:
            for p_px in players_px:
                if p_px:
                    mapped_players.append(
                        [
                            (int(round(vx + p[0] * sx)), int(round(vy + p[1] * sy)), float(p[2]))
                            for p in p_px
                        ]
                    )
                else:
                    mapped_players.append(None)

        # Project gesture radial ring hand coordinates onto the canvas (without mutating original dict)
        mapped_gesture = gesture_info
        if gesture_info and gesture_info.get("hand_pos"):
            g_ref_w, g_ref_h = gesture_src_size if gesture_src_size is not None else (ref_w, ref_h)
            gsx = vw / float(max(1, g_ref_w))
            gsy = vh / float(max(1, g_ref_h))
            hx, hy = gesture_info["hand_pos"]
            mapped_gesture = dict(gesture_info)
            mapped_gesture["hand_pos"] = (int(round(vx + hx * gsx)), int(round(vy + hy * gsy)))

        return canvas, (vx, vy, vw, vh), mapped_players, mapped_gesture

    def draw_spatial_debug(
        self,
        frame: np.ndarray,
        kinect_joints: Optional[List[Tuple[float, float, float, float]]] = None,
        body_cache_summary: Optional[Dict[str, Any]] = None,
        depth_source: str = "MONO-SCALE",
        stereo_lean_m: float = 0.0,
        low_light_gamma: float = 1.0,
        pixel_joints: Optional[List[Tuple[int, int, float]]] = None,
        camera_pitch_deg: float = 0.0,
        video_rect: Optional[Tuple[int, int, int, int]] = None,
        cpu_usage_pct: Optional[float] = None,
        ram_usage_mb: Optional[float] = None,
        cam_fps: float = 0.0,
        track_fps: float = 0.0,
        pip_mode: bool = False,
    ) -> np.ndarray:
        """
        Renders lightweight (< 0.3 ms) spatial debug guides strictly on the preview window ([D] key):
          1. Safe framing margin (4% inset) & subtle 4-slot lateral dividers.
          2. Detected floor horizon line (`floor_y_norm`) with perspective play-zone trapezoid.
          3. Just Dance-style glowing Hand Gloves ("Luvas") on Left & Right hands (color-coded for
             TRACKED vs INFERRED state and pulsing with live hand energy).
          4. Top-Down X-Z Mini-Radar (Kinect Studio style) showing real room Z [1.5m..3.6m],
             ideal Kinect play-zone [1.75m..3.40m], torso position, and frontal hand reach.
          5. Live 8-articulation EnergyFactor bar (`SL/EL/SR/ER | HL/KL/HR/KR`, `0.30` Perfect
             threshold tick, Arms/Legs split, `rad/s`) + Right-Hand `m/s` / `g` force readout
             (for phone accelerometer correlation), SessionBodyCache (`Arm`, `Leg`), `Pitch`,
             low-light gamma, and live process `CPU` (%) + `RAM` (MB) usage.
          6. In PiP mode (`pip_mode=True`), switches automatically to an ultra-compact frosted
             debug HUD so FPS, CPU/RAM, hand energy, and depth stay crisp without crowding PiP.
        """
        if not self.debug_overlay or frame is None:
            return frame

        fh, fw = frame.shape[:2]
        if fw < 160 or fh < 120:
            return frame

        # Align spatial guides (safe framing margin, 4-slot dividers, floor line) to the actual
        # fitted camera video_rect when rendering on an independent letterboxed UI canvas.
        if video_rect is not None and len(video_rect) == 4:
            vx, vy, vw, vh = video_rect
        else:
            vx, vy, vw, vh = 0, 0, fw, fh

        summ = body_cache_summary or {}
        z_readout = "Z: --"
        if kinect_joints and len(kinect_joints) >= 12:
            hip_0 = kinect_joints[0]
            z_readout = f"Z:{hip_0[2]:.2f}m  X:{hip_0[0]:+.2f}m"

        if not pip_mode:
            # 1. Safe framing margin (4% where SessionBodyCache learns bones) + 4-slot vertical guides
            mx, my = vx + int(vw * 0.04), vy + int(vh * 0.04)
            mx1, my1 = vx + vw - int(vw * 0.04), vy + vh - int(vh * 0.04)
            cv2.rectangle(frame, (mx, my), (mx1, my1), (70, 95, 110), 1, cv2.LINE_AA)
            for frac in (0.25, 0.50, 0.75):
                sx = vx + int(vw * frac)
                col = (95, 145, 165) if abs(frac - 0.50) < 0.01 else (55, 75, 85)
                for yy in range(my, my1, 18):
                    cv2.line(frame, (sx, yy), (sx, min(my1, yy + 8)), col, 1, cv2.LINE_AA)

            # 2. Detected floor line & perspective play-zone trapezoid
            floor_y_norm = summ.get("floor_y_norm")
            floor_y = vy + (int(vh * float(floor_y_norm)) if floor_y_norm is not None else int(vh * 0.88))
            floor_y = max(vy + int(vh * 0.55), min(vy + vh - 10, floor_y))
            floor_col = COLOR_STATUS_OK if floor_y_norm is not None else (90, 150, 210)
            for xx in range(mx, mx1, 16):
                cv2.line(frame, (xx, floor_y), (min(mx1, xx + 9), floor_y), floor_col, 1, cv2.LINE_AA)
            # Perspective side rays from vanishing band toward floor corners
            van_y = max(my + 20, floor_y - int(vh * 0.22))
            cv2.line(frame, (vx + int(vw * 0.28), van_y), (mx, floor_y), (60, 110, 95), 1, cv2.LINE_AA)
            cv2.line(frame, (vx + int(vw * 0.72), van_y), (mx1, floor_y), (60, 110, 95), 1, cv2.LINE_AA)
            floor_lbl = f"FLOOR ({floor_y_norm:.2f})" if floor_y_norm is not None else "FLOOR (est)"
            cv2.putText(frame, floor_lbl, (mx + 6, floor_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, floor_col, 1, cv2.LINE_AA)

            # 3. Top-Down X-Z Mini-Radar (bottom-right above shortcut bar)
            rw, rh = 156, 128
            rx = fw - rw - 16
            ry = max(120, fh - rh - 54)
            draw_rounded_glass_pill(frame, rx, ry, rw, rh, radius=10, bg_color=COLOR_GLASS_BG, alpha=0.80, border_color=(95, 130, 160))
            cv2.putText(frame, f"RADAR X/Z  [{depth_source}]", (rx + 8, ry + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.31, COLOR_NEON_CYAN, 1, cv2.LINE_AA)

            # Radar plot area: X in [-1.2m..+1.2m], Z in [1.2m..3.6m] (camera at top center)
            px0, py0, pw, ph = rx + 10, ry + 22, rw - 20, rh - 38
            cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), (45, 58, 72), 1)

            def _xz_to_px(xm: float, zm: float) -> Tuple[int, int]:
                nx = max(0.0, min(1.0, (xm + 1.2) / 2.4))
                nz = max(0.0, min(1.0, (zm - 1.2) / 2.4))
                return int(px0 + nx * pw), int(py0 + nz * ph)

            # Ideal Kinect play-zone band [1.75m .. 3.40m]
            _, zy_near = _xz_to_px(0.0, 1.75)
            _, zy_far = _xz_to_px(0.0, 3.40)
            cv2.line(frame, (px0, zy_near), (px0 + pw, zy_near), (70, 150, 90), 1)
            cv2.line(frame, (px0, zy_far), (px0 + pw, zy_far), (70, 130, 90), 1)
            # Center X=0 line & camera triangle
            cx_rad = px0 + pw // 2
            cv2.line(frame, (cx_rad, py0), (cx_rad, py0 + ph), (50, 65, 80), 1)
            cv2.circle(frame, (cx_rad, py0 + 3), 3, COLOR_NEON_CYAN, -1, cv2.LINE_AA)

            if kinect_joints and len(kinect_joints) >= 12:
                hip = kinect_joints[0]
                hl = kinect_joints[7]
                hr = kinect_joints[11]
                # The engine's X already grows to the right of the mirrored preview
                hx, hy_r = _xz_to_px(hip[0], hip[2])
                lx, ly_r = _xz_to_px(hl[0], hl[2])
                rx_h, ry_h = _xz_to_px(hr[0], hr[2])
                cv2.line(frame, (hx, hy_r), (lx, ly_r), COLOR_P1_LEFT, 2, cv2.LINE_AA)
                cv2.line(frame, (hx, hy_r), (rx_h, ry_h), COLOR_P1_RIGHT, 2, cv2.LINE_AA)
                z_ok = 1.75 <= hip[2] <= 3.40
                cv2.circle(frame, (hx, hy_r), 5, COLOR_STATUS_OK if z_ok else COLOR_STATUS_WAIT, -1, cv2.LINE_AA)
                cv2.circle(frame, (lx, ly_r), 3, COLOR_P1_HAND_L, -1, cv2.LINE_AA)
                cv2.circle(frame, (rx_h, ry_h), 3, COLOR_P1_HAND_R, -1, cv2.LINE_AA)

            cv2.putText(frame, z_readout, (rx + 8, ry + rh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

        # 3.5 Compute live 8-articulation EnergyFactor + Right-Hand linear speed / g (phone accel reference)
        now_dbg = time.perf_counter()
        ef_snap = self._energy_meter.update(kinect_joints, now=now_dbg)
        self._dbg_ef_snapshot = ef_snap
        if kinect_joints and len(kinect_joints) >= 12:
            sr = kinect_joints[8]
            hr = kinect_joints[11]
            rel_hr = (hr[0] - sr[0], hr[1] - sr[1], hr[2] - sr[2])
            is_dup_hr = (
                self._dbg_prev_hr is not None
                and self._dbg_prev_t is not None
                and (now_dbg - self._dbg_prev_t) <= 0.15
                and max(
                    abs(rel_hr[0] - self._dbg_prev_hr[0]),
                    abs(rel_hr[1] - self._dbg_prev_hr[1]),
                    abs(rel_hr[2] - self._dbg_prev_hr[2]),
                ) < 1e-7
            )
            if not is_dup_hr:
                if self._dbg_prev_hr is not None and self._dbg_prev_t is not None:
                    dt_dbg = now_dbg - self._dbg_prev_t
                    if 0.008 <= dt_dbg <= 0.15:
                        raw_vr = (
                            (rel_hr[0] - self._dbg_prev_hr[0]) / dt_dbg,
                            (rel_hr[1] - self._dbg_prev_hr[1]) / dt_dbg,
                            (rel_hr[2] - self._dbg_prev_hr[2]) / dt_dbg,
                        )
                        raw_spd = math.sqrt(sum(v * v for v in raw_vr))
                        # At the observed 15-30 Hz inference cadence, a one-frame
                        # landmark jump looked like 20-25g. The debug meter therefore
                        # uses a bounded, time-based velocity estimate.
                        speed_scale = min(1.0, 5.0 / max(raw_spd, 1e-6))
                        vr = tuple(v * speed_scale for v in raw_vr)
                        vel_alpha = 1.0 - math.exp(-dt_dbg / 0.12)
                        if self._dbg_filtered_vr is None:
                            filtered_vr = vr
                        else:
                            filtered_vr = tuple(
                                old + vel_alpha * (new - old)
                                for old, new in zip(self._dbg_filtered_vr, vr, strict=False)
                            )
                        spd = math.sqrt(sum(v * v for v in filtered_vr))
                        ke = 0.5 * spd * spd
                        acc_g = 0.0
                        if self._dbg_prev_vr is not None:
                            dv = math.sqrt(
                                (filtered_vr[0] - self._dbg_prev_vr[0]) ** 2
                                + (filtered_vr[1] - self._dbg_prev_vr[1]) ** 2
                                + (filtered_vr[2] - self._dbg_prev_vr[2]) ** 2
                            )
                            acc_g = min(12.0, (dv / dt_dbg) / 9.81)
                        metric_alpha = 1.0 - math.exp(-dt_dbg / 0.18)
                        self._dbg_speed_ema += metric_alpha * (spd - self._dbg_speed_ema)
                        self._dbg_energy_ema += metric_alpha * (ke - self._dbg_energy_ema)
                        self._dbg_accel_g_ema += metric_alpha * (acc_g - self._dbg_accel_g_ema)
                        self._dbg_prev_vr = filtered_vr
                        self._dbg_filtered_vr = filtered_vr
                    else:
                        self._dbg_prev_vr = None
                        self._dbg_filtered_vr = None
                self._dbg_prev_hr = rel_hr
                self._dbg_prev_t = now_dbg
        else:
            self._dbg_speed_ema *= 0.80
            self._dbg_energy_ema *= 0.80
            self._dbg_accel_g_ema *= 0.80
            self._dbg_prev_hr = None
            self._dbg_prev_vr = None
            self._dbg_filtered_vr = None
            self._dbg_prev_t = None

        # 3.6 Just Dance-style glowing Hand Gloves ("Luvas") on the silhouette (Left=Cyan, Right=Magenta)
        if pixel_joints and len(pixel_joints) >= 12:
            glove_specs = (
                (6, 7, "L", (255, 225, 45)),    # Left hand: Neon Cyan (BGR)
                (10, 11, "R", (220, 65, 255)),  # Right scoring hand: Just Dance Hot-Pink/Magenta (BGR)
            )
            pulse_r = int(min(10.0, self._dbg_speed_ema * 3.5))
            for wi, hi, tag, base_col in glove_specs:
                wr = pixel_joints[wi]
                hd = pixel_joints[hi]
                wx, wy = int(round(wr[0])), int(round(wr[1]))
                hx, hy = int(round(hd[0])), int(round(hd[1]))
                if not (0 <= hx < fw and 0 <= hy < fh):
                    continue
                conf_h = float(kinect_joints[hi][3]) if (kinect_joints and len(kinect_joints) > hi) else float(hd[2])
                is_inferred = conf_h < TRACKED_MIN_CONF
                col = (40, 195, 255) if is_inferred else base_col  # Amber if INFERRED

                # Glove size scales naturally with observed 2D wrist->hand length
                hand_px = math.hypot(hx - wx, hy - wy)
                rad = max(12, min(28, int(round(max(14.0, hand_px * 0.72)))))
                gx = int(round(0.35 * wx + 0.65 * hx))
                gy = int(round(0.35 * wy + 0.65 * hy))

                # Translucent glowing glove fill on tight local ROI (< 0.08 ms)
                pad = rad + 14
                x0, y0 = max(0, gx - pad), max(0, gy - pad)
                x1, y1 = min(fw, gx + pad), min(fh, gy + pad)
                if x1 > x0 and y1 > y0:
                    sub = frame[y0:y1, x0:x1]
                    glow = sub.copy()
                    # Cuff (wrist) + palm capsule forming a distinct glove silhouette
                    cv2.line(glow, (wx - x0, wy - y0), (hx - x0, hy - y0), col, max(10, int(rad * 1.15)), cv2.LINE_AA)
                    cv2.circle(glow, (hx - x0, hy - y0), rad, col, -1, cv2.LINE_AA)
                    cv2.addWeighted(glow, 0.38 if is_inferred else 0.52, sub, 0.62 if is_inferred else 0.48, 0, dst=sub)

                # Crisp neon glove outline + energy aura ring
                cv2.circle(frame, (hx, hy), rad, COLOR_TEXT_WHITE if not is_inferred else col, 2, cv2.LINE_AA)
                if not is_inferred:
                    cv2.circle(frame, (hx, hy), rad + 4 + pulse_r, col, 1, cv2.LINE_AA)
                lbl = f"{tag}:INF" if is_inferred else tag
                cv2.putText(frame, lbl, (hx - 8, hy - rad - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

        # 4. Compact SessionBodyCache + 8-Articulation EnergyFactor + CPU/RAM badge
        acc_g = self._dbg_accel_g_ema
        ef_val = ef_snap.energy_factor
        ef_pct = ef_snap.percent
        arms_pct = int(round(min(1.5, ef_snap.arms_energy) * 100.0))
        legs_pct = int(round(min(1.5, ef_snap.legs_energy) * 100.0))
        if ef_val >= self._energy_meter.SWEAT_THRESHOLD:
            ef_tag, ef_col = "SWEAT", (220, 95, 255)      # High intensity (Sweat peak)
        elif ef_val >= self._energy_meter.PERFECT_THRESHOLD:
            ef_tag, ef_col = "PERF+", COLOR_STATUS_OK     # Above the Perfect floor (1.8 rad/s)
        elif ef_val >= self._energy_meter.STILL_THRESHOLD:
            ef_tag, ef_col = "LOW", COLOR_STATUS_WAIT     # Moving lightly
        else:
            ef_tag, ef_col = "STILL", COLOR_NEON_CYAN     # Calm / resting

        cpu_val = float(cpu_usage_pct) if cpu_usage_pct is not None else 0.0
        ram_val = float(ram_usage_mb) if ram_usage_mb is not None else 0.0
        if cpu_val >= 80.0:
            sys_col = (75, 85, 255)       # High CPU load warning (Red)
        elif cpu_val >= 55.0:
            sys_col = COLOR_STATUS_WAIT   # Moderate-high CPU load (Amber)
        else:
            sys_col = COLOR_STATUS_OK     # Healthy CPU load (Green)
        sys_line = (
            f"CPU: {cpu_val:4.1f}%  |  RAM: {ram_val:.0f} MB"
            if (cpu_usage_pct is not None or ram_usage_mb is not None)
            else "CPU: --.-%  |  RAM: --- MB"
        )

        if pip_mode:
            # High-contrast, large-print PiP Debug HUD scaled for the downscaled 320px PiP window
            # (compute_ui_canvas_size renders at >=720x480 before OpenCV shrinks it to ~320x180,
            # so bold DUPLEX fonts scaled to canvas dimensions remain effortless to read at a glance.)
            s = max(0.40, min(1.35, min(fw / 760.0, fh / 480.0)))
            pad = max(6, int(round(10 * s)))
            pw = max(120, fw - 2 * pad)
            inner_pad = max(8, int(round(16 * s)))
            max_txt_w = max(80, pw - 2 * inner_pad)

            def _put_pip_text(
                text: str,
                x_left: int,
                y_base: int,
                target_scale: float,
                thick: int,
                col: Tuple[int, int, int],
            ) -> None:
                sc = target_scale
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, thick)
                if tw > max_txt_w and tw > 0:
                    sc = max(0.30, sc * (max_txt_w / float(tw)))
                sh_off = max(1, (thick // 2) + 1)
                cv2.putText(
                    frame,
                    text,
                    (x_left + sh_off, y_base + sh_off),
                    cv2.FONT_HERSHEY_DUPLEX,
                    sc,
                    (8, 10, 14),
                    thick + 1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    text,
                    (x_left, y_base),
                    cv2.FONT_HERSHEY_DUPLEX,
                    sc,
                    col,
                    thick,
                    cv2.LINE_AA,
                )

            # Top full-width PiP banner: big bold CPU & RAM on Row 1, FPS on Row 2
            ph_top = max(44, int(round(116 * s)))
            rad = max(6, int(round(12 * s)))
            draw_rounded_glass_pill(
                frame,
                pad,
                pad,
                pw,
                ph_top,
                radius=rad,
                bg_color=COLOR_GLASS_BG,
                alpha=0.88,
                border_color=sys_col,
                border_thickness=max(1, int(round(2 * s))),
            )
            pip_sys_line = (
                f"CPU {cpu_val:.1f}%  |  RAM {ram_val:.0f} MB"
                if (cpu_usage_pct is not None or ram_usage_mb is not None)
                else "CPU --.-%  |  RAM --- MB"
            )
            _put_pip_text(
                pip_sys_line,
                pad + inner_pad,
                pad + int(round(54 * s)),
                target_scale=1.45 * s,
                thick=max(1, int(round(3 * s))),
                col=sys_col,
            )
            fps_col = COLOR_STATUS_WAIT if (1.0 < track_fps < 26.0) else COLOR_NEON_CYAN
            short_src = "ST" if depth_source == "STEREO" else "MN"
            _put_pip_text(
                f"CAM {cam_fps:.0f}  |  AI {track_fps:.0f} FPS  [{short_src}]",
                pad + inner_pad,
                pad + int(round(98 * s)),
                target_scale=0.92 * s,
                thick=max(1, int(round(2 * s))),
                col=fps_col,
            )

            # Bottom full-width PiP bar: Energy Factor + Z distance + thick force bar
            ph_bot = max(28, int(round(66 * s)))
            by_pip = max(pad + ph_top + 6, fh - ph_bot - pad)
            draw_rounded_glass_pill(
                frame,
                pad,
                by_pip,
                pw,
                ph_bot,
                radius=rad,
                bg_color=COLOR_GLASS_BG,
                alpha=0.84,
                border_color=(95, 130, 160),
            )
            _put_pip_text(
                f"EF {ef_val:.2f} ({ef_pct}%) A:{arms_pct} L:{legs_pct} | {z_readout}",
                pad + inner_pad,
                by_pip + int(round(34 * s)),
                target_scale=0.80 * s,
                thick=max(1, int(round(2 * s))),
                col=ef_col,
            )
            bar_x = pad + inner_pad
            bar_y = by_pip + int(round(46 * s))
            bar_w = max_txt_w
            bar_h = max(4, int(round(10 * s)))
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (42, 54, 68), -1)
            fill_w = int(bar_w * min(1.0, ef_val))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), ef_col, -1)
            tick_x = bar_x + int(bar_w * self._energy_meter.PERFECT_THRESHOLD)
            cv2.line(frame, (tick_x, bar_y - 1), (tick_x, bar_y + bar_h + 1), COLOR_TEXT_WHITE, max(1, int(round(2 * s))))
            return frame

        bones = summ.get("bones_cm") or {}
        bw, bh = 336, 146
        bx, by = 16, max(120, fh - bh - 54)
        draw_rounded_glass_pill(frame, bx, by, bw, bh, radius=10, bg_color=COLOR_GLASS_BG, alpha=0.82, border_color=(95, 130, 160))

        cv2.putText(
            frame,
            f"EF: {ef_val:.2f} ({ef_pct}%) [{ef_tag}]  A:{arms_pct}% L:{legs_pct}%",
            (bx + 8, by + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            ef_col,
            1,
            cv2.LINE_AA,
        )
        # Main EnergyFactor bar (0.00..1.00) with crisp Perfect-floor tick
        bar_x, bar_y, bar_w, bar_h = bx + 8, by + 22, bw - 16, 6
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (42, 54, 68), -1)
        fill_w = int(bar_w * min(1.0, ef_val))
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), ef_col, -1)
        tick_x = bar_x + int(bar_w * self._energy_meter.PERFECT_THRESHOLD)
        cv2.line(frame, (tick_x, bar_y - 1), (tick_x, bar_y + bar_h + 1), COLOR_TEXT_WHITE, 1)

        # 8-Articulation mini-bar strip: Arms (SL EL SR ER) | Legs (HL KL HR KR)
        slot_w = 34
        slot_gap = 5
        split_gap = 8
        mini_y = by + 33
        mini_h = 11
        for j_i, j_name in enumerate(ARTICULATION_NAMES):
            sx = bx + 8 + j_i * (slot_w + slot_gap) + (split_gap if j_i >= 4 else 0)
            j_val = min(1.0, max(0.0, ef_snap.per_joint[j_i]))
            if j_val >= self._energy_meter.SWEAT_THRESHOLD:
                j_col = (220, 95, 255)
            elif j_val >= self._energy_meter.PERFECT_THRESHOLD:
                j_col = COLOR_STATUS_OK
            elif j_val >= self._energy_meter.STILL_THRESHOLD:
                j_col = COLOR_STATUS_WAIT
            else:
                j_col = (95, 145, 165)
            cv2.rectangle(frame, (sx, mini_y), (sx + slot_w, mini_y + mini_h), (34, 44, 56), -1)
            j_fill = int(slot_w * j_val)
            if j_fill > 0:
                cv2.rectangle(frame, (sx, mini_y), (sx + j_fill, mini_y + mini_h), j_col, -1)
            cv2.putText(frame, j_name, (sx + 7, mini_y + mini_h + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.28, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
        div_x = bx + 8 + 4 * (slot_w + slot_gap) + 1
        cv2.line(frame, (div_x, mini_y - 1), (div_x, mini_y + mini_h + 11), (85, 110, 130), 1)

        pct_val = int(summ.get("learning_pct", 0))
        apose_tag = " [A-LOCK]" if summ.get("a_pose_locked") else ""
        skin_tag = " | Skin:OK" if summ.get("skin_shirt_ready") else ""
        arm_s = f"Arm:{bones['upper_arm']:.0f}/{bones['forearm']:.0f}" if ("upper_arm" in bones and "forearm" in bones) else "Arm:..."
        leg_s = f"Leg:{bones['thigh']:.0f}/{bones['calf']:.0f}" if ("thigh" in bones and "calf" in bones) else "Leg:..."
        gamma_s = f"Gam:{low_light_gamma:.2f}" if low_light_gamma < 0.96 else "Light:OK"
        pitch_s = f"Pitch:{camera_pitch_deg:+.1f}d" if abs(camera_pitch_deg) >= 0.5 else "Pitch:0d"
        lean_s = f"Lean:{stereo_lean_m*100:+.0f}cm" if abs(stereo_lean_m) >= 0.01 else "Lean:0"

        cv2.putText(
            frame,
            f"HandR: {self._dbg_speed_ema:.2f}m/s | {acc_g:.1f}g | w:{ef_snap.mean_rad_s:.2f} rad/s",
            (bx + 8, by + 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            COLOR_NEON_CYAN,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(frame, f"Body:{pct_val}%{apose_tag} | {arm_s} | {leg_s}", (bx + 8, by + 91), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{pitch_s} | {lean_s} | {gamma_s}{skin_tag}", (bx + 8, by + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.31, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
        cv2.putText(frame, sys_line, (bx + 8, by + 131), cv2.FONT_HERSHEY_DUPLEX, 0.40, sys_col, 1, cv2.LINE_AA)

        return frame

    def draw_player_silhouette(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int] = COLOR_P1_SILHOUETTE,
        alpha: float = 0.28,
        pixelated: bool = False,
        outline: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Renders the player silhouette ("sombrinha") and its contour (`outline`, default `color`) from the mask,
        preserving interior gaps (e.g., between arms and waist or between legs).
        Smooth anti-aliased edge by default (Accurate cutout); with `pixelated=True` (Fast silhouette)
        the mask blocks are kept as square pixels with a stepped outline, like the PS Camera
        silhouette in the original console games.
        frame: BGR image (mirrored if preview is mirrored).
        mask: binary uint8 mask (native 320x240 or full frame).
        """
        if mask is None or not np.any(mask):
            return frame

        try:
            fh, fw = frame.shape[:2]
            mh, mw = mask.shape[:2]

            # Find tight bounding box in mask space via 1D row/col projections (zero full 2D int64 allocs)
            row_any = np.flatnonzero(mask.any(axis=1))
            if row_any.size == 0:
                return frame
            col_any = np.flatnonzero(mask.any(axis=0))
            pad_m = 4
            mx0 = max(0, int(col_any[0]) - pad_m)
            my0 = max(0, int(row_any[0]) - pad_m)
            mx1 = min(mw, int(col_any[-1]) + 1 + pad_m)
            my1 = min(mh, int(row_any[-1]) + 1 + pad_m)

            # Map tight ROI to frame coordinates
            sx = fw / float(mw)
            sy = fh / float(mh)
            x0 = max(0, int(math.floor(mx0 * sx)))
            y0 = max(0, int(math.floor(my0 * sy)))
            x1 = min(fw, int(math.ceil(mx1 * sx)))
            y1 = min(fh, int(math.ceil(my1 * sy)))
            rw, rh = x1 - x0, y1 - y0
            if rw <= 0 or rh <= 0:
                return frame

            mask_roi = mask[my0:my1, mx0:mx1]
            if pixelated:
                # Nearest-neighbour keeps the Fast mask's 4x4 blocks as visible square pixels
                if mask_roi.shape[0] != rh or mask_roi.shape[1] != rw:
                    mask_roi = cv2.resize(mask_roi, (rw, rh), interpolation=cv2.INTER_NEAREST)
                _, bin_roi = cv2.threshold(mask_roi, 127, 255, cv2.THRESH_BINARY)
            elif mask_roi.shape[0] != rh or mask_roi.shape[1] != rw:
                # Blur on small native ROI (<= 320x240) BEFORE linear upscaling: same smooth
                # anti-aliased edge as full-res GaussianBlur at ~5x lower CPU cost!
                smooth_small = cv2.GaussianBlur(mask_roi, (3, 3), 0)
                up_mask = cv2.resize(smooth_small, (rw, rh), interpolation=cv2.INTER_LINEAR)
                _, bin_roi = cv2.threshold(up_mask, 127, 255, cv2.THRESH_BINARY)
            else:
                _, bin_roi = cv2.threshold(mask_roi, 127, 255, cv2.THRESH_BINARY)

            if not np.any(bin_roi):
                return frame

            # 1. Exact pixel-accurate translucent tint ("sombrinha") preserving interior gaps (arms/legs)
            # Uses pre-allocated scratch buffers + OpenCV C++ SIMD uint8 ops (zero per-frame allocs).
            roi = frame[y0:y1, x0:x1]
            if (
                self._sil_tinted_buf is None
                or self._sil_tinted_buf.shape[0] < fh
                or self._sil_tinted_buf.shape[1] < fw
                or self._sil_tinted_buf.shape[2] != frame.shape[2]
            ):
                self._sil_tinted_buf = np.empty((fh, fw, frame.shape[2]), dtype=np.uint8)
                self._sil_blended_buf = np.empty((fh, fw, frame.shape[2]), dtype=np.uint8)
            tinted = self._sil_tinted_buf[:rh, :rw]
            blended = self._sil_blended_buf[:rh, :rw]
            tinted[:, :] = color
            cv2.addWeighted(tinted, alpha, roi, 1.0 - alpha, 0, dst=blended)
            cv2.copyTo(blended, bin_roi, roi)

            # 2. Smooth anti-aliased contour (CHAIN_APPROX_SIMPLE cuts contour vertex overhead by ~6x)
            contours, _ = cv2.findContours(bin_roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(roi, contours, -1, outline or color, 2, cv2.LINE_8 if pixelated else cv2.LINE_AA)
        except Exception as exc:
            if not self._warned_silhouette_err:
                print(f"[WARN] Silhouette overlay rendering error: {exc}")
                self._warned_silhouette_err = True
        return frame

    def draw_multi_player_silhouettes(
        self,
        frame: np.ndarray,
        player_index_mask: np.ndarray,
        alpha: float = 0.66,
        pixelated: bool = False,
    ) -> np.ndarray:
        """
        Renders each player of the index mask as a flat light grey cutout. A single player gets a dark edge; with
        two or more in the mask the edge is the player color.
        """
        if player_index_mask is None or not np.any(player_index_mask):
            return frame

        max_val = int(np.max(player_index_mask))
        if max_val > 6:
            # Legacy binary mask (255): a single player
            return self.draw_player_silhouette(
                frame, player_index_mask, color=COLOR_PLAYER_GREY, alpha=alpha, pixelated=pixelated,
                outline=COLOR_PLAYER_EDGE,
            )

        if self._p_mask_buf is None or self._p_mask_buf.shape != player_index_mask.shape:
            self._p_mask_buf = np.empty(player_index_mask.shape, dtype=np.uint8)

        active_slots = range(min(max_val, len(PLAYER_PALETTES)))
        for slot_idx in active_slots:
            p_idx = slot_idx + 1
            cv2.compare(player_index_mask, p_idx, cv2.CMP_EQ, dst=self._p_mask_buf)
            if cv2.countNonZero(self._p_mask_buf) > 0:
                frame = self.draw_player_silhouette(
                    frame, self._p_mask_buf, color=COLOR_PLAYER_GREY, alpha=alpha, pixelated=pixelated,
                    outline=PLAYER_PALETTES[slot_idx]["silhouette"] if max_val >= 2 else COLOR_PLAYER_EDGE,
                )
        return frame

    def draw_depth_room(self, frame: np.ndarray, video_rect: Tuple[int, int, int, int]) -> None:
        """Turns the camera picture into the dark grey room of the Kinect Studio depth view (in place)."""
        vx, vy, vw, vh = video_rect
        roi = frame[vy : vy + vh, vx : vx + vw]
        if roi.size == 0:
            return
        grey = cv2.convertScaleAbs(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), alpha=ROOM_GREY_GAIN)
        cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR, dst=roi)

    def draw_skeleton(
        self,
        frame: np.ndarray,
        pixel_joints: List[Tuple[float, float, float]],
        player_idx: int = 0,
        show_badge: bool = False,
        joint_conf: Optional[List[float]] = None,
    ) -> np.ndarray:
        """
        Renders the 25 Kinect v2 joints like Kinect Studio: thin bones and small square joints, green / white when
        the game reads them as Tracked, orange when Inferred, nothing when NotTracked.
        joint_conf: the confidences published to the game (default: the ones in `pixel_joints`).
        """
        if not pixel_joints or len(pixel_joints) < JOINT_COUNT:
            return frame

        h, w = frame.shape[:2]
        conf = joint_conf if joint_conf is not None and len(joint_conf) >= JOINT_COUNT else [p[2] for p in pixel_joints]
        pts = [(int(p[0]), int(p[1])) for p in pixel_joints[:JOINT_COUNT]]
        shown = [conf[i] >= INFERRED_MIN_CONF and 0 <= x < w and 0 <= y < h for i, (x, y) in enumerate(pts)]
        scale = min(w, h) / 330.0
        thick = max(1, int(round(scale)))
        half = max(2, int(round(scale * 1.6)))

        for a, b in KINECT_CONNECTIONS:
            if shown[a] and shown[b]:
                tracked = min(conf[a], conf[b]) >= TRACKED_MIN_CONF
                cv2.line(frame, pts[a], pts[b], COLOR_BONE_TRACKED if tracked else COLOR_BONE_INFERRED, thick, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            if shown[i]:
                color = COLOR_JOINT_TRACKED if conf[i] >= TRACKED_MIN_CONF else COLOR_BONE_INFERRED
                cv2.rectangle(frame, (x - half, y - half), (x + half, y + half), color, -1)

        if show_badge and 0 <= pts[HEAD][0] < w and 0 <= pts[HEAD][1] < h:
            pal = PLAYER_PALETTES.get(int(player_idx), PLAYER_PALETTES[0])
            bx = max(8, min(w - 42, pts[HEAD][0] - 16))
            by = max(24, pts[HEAD][1] - 20)
            draw_rounded_glass_pill(frame, bx - 2, by - 18, 36, 22, radius=7, bg_color=(18, 22, 30), alpha=0.82, border_color=pal["silhouette"])
            cv2.putText(frame, pal["label"], (bx + 5, by - 2), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    def draw_gesture_feedback(
        self,
        frame: np.ndarray,
        gesture_info: Dict[str, Any],
        max_players: int = 1,
    ) -> np.ndarray:
        """
        Renders glowing radial progress ring directly around the dancer's raised hand.
        """
        if not gesture_info:
            return frame

        fh, fw = frame.shape[:2]
        holding = gesture_info.get("holding", False)
        feedback_active = gesture_info.get("feedback_active", False)
        progress = float(gesture_info.get("progress", 0.0))
        target_s = float(gesture_info.get("target", 2.0))
        elapsed = min(target_s, float(gesture_info.get("elapsed", 0.0)))
        p_idx = gesture_info.get("player_idx")
        hand_pos = gesture_info.get("hand_pos")

        if not holding and not feedback_active:
            return frame

        p_tag = f"P{p_idx + 1} " if (p_idx is not None and max_players >= 2) else ""

        if hand_pos is not None:
            hx, hy = int(hand_pos[0]), int(hand_pos[1])
            hx = max(50, min(fw - 50, hx))
            hy = max(50, min(fh - 50, hy))
            r = 34

            if feedback_active:
                # Success pulse: expanding neon green ripple waves
                pulse_phase = int((time.time() * 9) % 3)
                for pr, pa in [(r + 4, 2), (r + 10 + pulse_phase * 3, 1)]:
                    cv2.circle(frame, (hx, hy), pr, COLOR_STATUS_OK, pa, cv2.LINE_AA)
                cv2.circle(frame, (hx, hy), r, (15, 25, 20), -1)
                cv2.circle(frame, (hx, hy), r, COLOR_STATUS_OK, 2, cv2.LINE_AA)

                # Floating pill label
                pill_w, pill_h = 170, 32
                px = max(10, min(fw - pill_w - 10, hx - pill_w // 2))
                py = max(10, hy - r - 38) if hy - r - 38 > 10 else hy + r + 10
                draw_rounded_glass_pill(frame, px, py, pill_w, pill_h, radius=8, bg_color=(10, 24, 16), alpha=0.85, border_color=COLOR_STATUS_OK)
                cv2.putText(frame, f"{p_tag}ENTER SENT! OK", (px + 16, py + 21), cv2.FONT_HERSHEY_DUPLEX, 0.44, COLOR_STATUS_OK, 1, cv2.LINE_AA)
            else:
                # Radial progress ring with glowing tip
                draw_rounded_glass_pill(frame, hx - r - 6, hy - r - 6, (r + 6) * 2, (r + 6) * 2, radius=r + 6, bg_color=(15, 18, 24), alpha=0.62, border_color=(50, 60, 75))
                cv2.circle(frame, (hx, hy), r, (40, 48, 62), 3, cv2.LINE_AA)

                deg = int(360.0 * min(1.0, max(0.0, progress)))
                if deg > 0:
                    cv2.ellipse(frame, (hx, hy), (r, r), -90, 0, deg, (0, 235, 255), 4, cv2.LINE_AA)
                    rad = math.radians(-90 + deg)
                    tip_x = int(hx + r * math.cos(rad))
                    tip_y = int(hy + r * math.sin(rad))
                    cv2.circle(frame, (tip_x, tip_y), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (tip_x, tip_y), 6, (0, 235, 255), 1, cv2.LINE_AA)

                # Floating countdown badge
                pill_w, pill_h = 176, 30
                px = max(10, min(fw - pill_w - 10, hx - pill_w // 2))
                py = max(10, hy - r - 36) if hy - r - 36 > 10 else hy + r + 10
                draw_rounded_glass_pill(frame, px, py, pill_w, pill_h, radius=8, bg_color=(18, 22, 30), alpha=0.82, border_color=(0, 235, 255))
                pct = int(progress * 100)
                txt = f"{p_tag}HOLD {elapsed:.1f}s ({pct}%)"
                cv2.putText(frame, txt, (px + 14, py + 20), cv2.FONT_HERSHEY_DUPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            # Fallback floating banner
            pill_w, pill_h = 320, 38
            px = (fw - pill_w) // 2
            py = max(68, fh - 64)
            if feedback_active:
                draw_rounded_glass_pill(frame, px, py, pill_w, pill_h, radius=10, bg_color=(10, 25, 18), alpha=0.85, border_color=COLOR_STATUS_OK)
                cv2.putText(frame, f"{p_tag}ENTER COMMAND SENT! OK", (px + 36, py + 25), cv2.FONT_HERSHEY_DUPLEX, 0.52, COLOR_STATUS_OK, 1, cv2.LINE_AA)
            else:
                draw_rounded_glass_pill(frame, px, py, pill_w, pill_h, radius=10, bg_color=(18, 22, 30), alpha=0.85, border_color=(0, 235, 255))
                pct = int(progress * 100)
                txt = f"{p_tag}HOLD ARM UP: {elapsed:.1f}s / {target_s:.1f}s ({pct}%)"
                cv2.putText(frame, txt, (px + 22, py + 24), cv2.FONT_HERSHEY_DUPLEX, 0.44, (0, 240, 255), 1, cv2.LINE_AA)

        return frame

    @staticmethod
    def _draw_rotate_phone_icon(frame: np.ndarray, cx: int, cy: int, now: float) -> None:
        """
        Draws a crisp anti-aliased vector icon showing a smartphone rotating from
        vertical (portrait) to horizontal (landscape) with a curved arrow.
        """
        # 1. Vertical phone (starting ghost outline on the left)
        vx0, vy0 = cx - 15, cy - 11
        vx1, vy1 = cx - 3, cy + 10
        ghost_col = (155, 168, 185)
        cv2.rectangle(frame, (vx0, vy0), (vx1, vy1), ghost_col, 1, cv2.LINE_AA)
        # Small home bar / indicator on bottom of vertical phone
        cv2.line(frame, (vx0 + 4, vy1 - 3), (vx1 - 4, vy1 - 3), ghost_col, 1, cv2.LINE_AA)

        # 2. Target horizontal phone (bright highlighted landscape outline on the right-bottom)
        hx0, hy0 = cx - 6, cy - 1
        hx1, hy1 = cx + 16, cy + 11
        # Subtle dark fill so it stands out cleanly over the ghost outline
        cv2.rectangle(frame, (hx0 + 1, hy0 + 1), (hx1 - 1, hy1 - 1), (28, 36, 48), -1)
        cv2.rectangle(frame, (hx0, hy0), (hx1, hy1), COLOR_TEXT_WHITE, 2, cv2.LINE_AA)
        # Landscape side home/camera bar
        cv2.line(frame, (hx1 - 3, hy0 + 3), (hx1 - 3, hy1 - 3), COLOR_STATUS_WAIT, 1, cv2.LINE_AA)

        # 3. Curved clockwise rotation arrow from vertical top to horizontal top
        pulse = 0.75 + 0.25 * math.sin(now * 4.5)
        arrow_col = (
            int(40 * pulse + 20),
            int(175 * pulse + 40),
            min(255, int(235 * pulse + 20)),
        )
        arc_cx, arc_cy = cx + 1, cy - 2
        cv2.ellipse(
            frame,
            (arc_cx, arc_cy),
            (10, 8),
            0,
            255,
            345,
            arrow_col,
            2,
            cv2.LINE_AA,
        )
        # Arrowhead pointing clockwise onto the horizontal phone
        tip_x, tip_y = cx + 11, cy - 4
        cv2.line(frame, (tip_x, tip_y), (tip_x - 4, tip_y - 2), arrow_col, 2, cv2.LINE_AA)
        cv2.line(frame, (tip_x, tip_y), (tip_x + 1, tip_y - 5), arrow_col, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_small_space_pill(frame: np.ndarray, y: int, notice: str) -> None:
        """Framing guide of Small Space Assist: shown only while the dancer touches the image border."""
        if notice == "edge":
            sub, border = "Too close to the edge: move to the middle", COLOR_STATUS_WAIT
        else:
            sub, border = "Arm out of view: completing your reach", COLOR_GLASS_BORDER
        draw_rounded_glass_pill(frame, 16, y, 260, 40, radius=10, bg_color=COLOR_GLASS_BG, alpha=0.74, border_color=border)
        cv2.putText(frame, "Small Space Assist active", (28, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, sub, (28, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

    def _draw_phone_orientation_pill(self, frame: np.ndarray, bot_y: int, now: float) -> None:
        """
        Renders a floating notification pill above the controls bar prompting the user
        to rotate their smartphone horizontally when portrait orientation is detected.
        """
        fh, fw = frame.shape[:2]
        notif_h = 44
        notif_w = min(fw - 24, 344)
        notif_x = (fw - notif_w) // 2
        notif_y = max(66, bot_y - notif_h - 8)

        draw_rounded_glass_pill(
            frame,
            notif_x,
            notif_y,
            notif_w,
            notif_h,
            radius=12,
            bg_color=(20, 24, 34),
            alpha=0.86,
            border_color=COLOR_STATUS_WAIT,
            border_thickness=1,
        )

        # Left icon: vertical -> horizontal phone rotation
        icon_cx = notif_x + 28
        icon_cy = notif_y + notif_h // 2
        self._draw_rotate_phone_icon(frame, icon_cx, icon_cy, now)

        # Right notification text (English)
        text_x = notif_x + 54
        title_scale = 0.42 if notif_w >= 300 else 0.36
        sub_scale = 0.31 if notif_w >= 300 else 0.27
        cv2.putText(
            frame,
            "Rotate your phone horizontally",
            (text_x, notif_y + 19),
            cv2.FONT_HERSHEY_DUPLEX,
            title_scale,
            COLOR_TEXT_WHITE,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Landscape mode recommended for tracking",
            (text_x, notif_y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            sub_scale,
            COLOR_TEXT_DIM,
            1,
            cv2.LINE_AA,
        )

    def draw_hud(
        self,
        frame: np.ndarray,
        camera_info_str: str,
        is_tracked: bool,
        cam_fps: float,
        track_fps: float,
        is_calibrated: bool,
        is_mirrored: bool = True,
        calibration_tier: str = "full_body",
        max_players: int = 1,
        tracked_mask: Optional[int] = None,
        phone_portrait_warning: bool = False,
        kinect_emu_status: Optional[Dict[str, Any]] = None,
        small_space_notice: Optional[str] = None,
    ) -> np.ndarray:
        """
        Renders the modern PlayStation-inspired floating glass pill HUD.
        `small_space_notice`: None = mode off, "" = on, "reach" / "edge" = framing guide to show.
        """
        now = time.time()
        fh, fw = frame.shape[:2]

        # Draw temporary mode switch toast notification if active
        if now - self._last_mode_switch_time < 1.6 and self._mode_switch_text:
            toast_w, toast_h = 290, 34
            tx = (fw - toast_w) // 2
            ty = max(70, fh // 2 - 17)
            draw_rounded_glass_pill(frame, tx, ty, toast_w, toast_h, radius=8, bg_color=(15, 20, 30), alpha=0.88, border_color=(0, 220, 255))
            cv2.putText(frame, self._mode_switch_text, (tx + 18, ty + 23), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Mode 2: Immersive off (returns clean camera frame)
        if self.hud_mode == 2:
            return frame

        if tracked_mask is None:
            tracked_mask = 1 if is_tracked else 0

        # =====================================================================
        # TOP RIGHT PILL: FPS & IPC BRIDGE TELEMETRY (Only in Full HUD)
        # =====================================================================
        right_w, right_h = 236, 44
        right_x, right_y = fw - right_w - 16, 14
        if self.hud_mode == 0:
            draw_rounded_glass_pill(frame, right_x, right_y, right_w, right_h, radius=12, bg_color=COLOR_GLASS_BG, alpha=0.74, border_color=COLOR_GLASS_BORDER)

            # IPC / Game Hook diagnostic status in Top-Right Pill
            emu_err = str((kinect_emu_status or {}).get("last_error_code") or "")
            emu_conn = bool((kinect_emu_status or {}).get("connected", False))
            problem = hook_problem_text(emu_err)
            if problem:
                ipc_dot_color = COLOR_STATUS_WAIT
                bridge_text = f"GAME: {problem}"
            elif emu_conn:
                ipc_dot_color = COLOR_STATUS_OK
                bridge_text = f"Just Dance Linked ({max_players}P)" if max_players >= 2 else "Connected to Just Dance"
            else:
                ipc_dot_color = COLOR_STATUS_OK
                bridge_text = f"Ready for Just Dance ({max_players}P)" if max_players >= 2 else "Ready for Just Dance"

            ipc_dot_x, ipc_dot_y = right_x + 18, right_y + 22
            cv2.circle(frame, (ipc_dot_x, ipc_dot_y), 4, ipc_dot_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (ipc_dot_x, ipc_dot_y), 6, ipc_dot_color, 1, cv2.LINE_AA)

            fps_text = f"CAM: {cam_fps:.0f} FPS  |  AI: {track_fps:.0f} FPS"
            fps_color = COLOR_STATUS_WAIT if (1.0 < track_fps < 26.0) else COLOR_NEON_CYAN
            cv2.putText(frame, fps_text, (right_x + 32, right_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fps_color, 1, cv2.LINE_AA)
            cv2.putText(frame, bridge_text, (right_x + 32, right_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, ipc_dot_color, 1, cv2.LINE_AA)

            # Subtle English Low-FPS warning pill when AI inference slips below 26 FPS
            if 1.0 < track_fps < 26.0:
                low_w, low_h = 236, 36
                low_x, low_y = fw - low_w - 16, 118
                draw_rounded_glass_pill(
                    frame, low_x, low_y, low_w, low_h,
                    radius=8, bg_color=(28, 22, 16), alpha=0.84,
                    border_color=COLOR_STATUS_WAIT, border_thickness=1,
                )
                cv2.putText(
                    frame, "CAMERA IS SLOW - Add light" if 1.0 < cam_fps < 26.0 else "LOW FPS - Close background apps",
                    (low_x + 12, low_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_STATUS_WAIT, 1, cv2.LINE_AA,
                )
                cv2.putText(
                    frame, "Dark rooms slow webcams down" if 1.0 < cam_fps < 26.0 else "Tip: try the Performance profile",
                    (low_x + 12, low_y + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (215, 220, 230), 1, cv2.LINE_AA,
                )

        # =====================================================================
        # RIGHT PILL (BELOW FPS): DANCER TRACKING STATUS (Visible in Full & Minimalist)
        # =====================================================================
        if max_players >= 2:
            active_ids = [i + 1 for i in range(max_players) if (tracked_mask & (1 << i))]
            if len(active_ids) == max_players:
                status_text = f"{max_players}P: " + "+".join(f"P{i}" for i in active_ids) + " ACTIVE"
                if len(status_text) > 20:
                    status_text = f"{max_players}P: ALL {max_players} ACTIVE"
                status_sub = "Full Squad Tracking" if max_players >= 3 else "Full Duo Tracking"
                badge_color = COLOR_STATUS_OK
            elif active_ids:
                joined = "+".join(f"P{i}" for i in active_ids)
                status_text = f"{max_players}P: {joined} ACTIVE"
                if len(status_text) > 20:
                    status_text = f"{max_players}P: {len(active_ids)}/{max_players} ACTIVE"
                status_sub = f"Waiting ({len(active_ids)}/{max_players} dancers)"
                first_pal = PLAYER_PALETTES.get(active_ids[0] - 1, PLAYER_PALETTES[0])
                badge_color = first_pal["silhouette"]
            else:
                status_text = "SEARCHING PLAYERS..."
                status_sub = "Step into camera frame"
                badge_color = COLOR_STATUS_WAIT
        else:
            if is_tracked:
                tier_desc = "Full Body Calibrated" if calibration_tier == "full_body" else "Flexible Half Body / Desk"
                status_text = "DANCER ACTIVE"
                status_sub = tier_desc if small_space_notice is None else "Small Space Assist"
                badge_color = COLOR_STATUS_OK
            else:
                status_text = "SEARCHING DANCER..."
                status_sub = "Step into camera frame"
                badge_color = COLOR_STATUS_WAIT

        status_w, status_h = 236, 44
        status_x = fw - status_w - 16
        # In Minimalist mode, place at top right (y=14); in Full HUD, stack directly below FPS pill (y=66)
        status_y = 14 if self.hud_mode == 1 else (right_y + right_h + 8)
        draw_rounded_glass_pill(frame, status_x, status_y, status_w, status_h, radius=12, bg_color=COLOR_GLASS_BG, alpha=0.78, border_color=badge_color)

        # Pulsing status dot
        pulse_r = int(5 + (math.sin(now * 4.0) + 1.0) * 1.5)
        dot_x, dot_y = status_x + 18, status_y + 22
        cv2.circle(frame, (dot_x, dot_y), pulse_r + 2, badge_color, 1, cv2.LINE_AA)
        cv2.circle(frame, (dot_x, dot_y), 4, badge_color, -1, cv2.LINE_AA)

        cv2.putText(frame, status_text, (status_x + 34, status_y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.42, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, status_sub, (status_x + 34, status_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        if small_space_notice and tracked_mask:
            self._draw_small_space_pill(frame, 14 if self.hud_mode == 1 else 66, small_space_notice)

        # In Minimalist Mode (hud_mode == 1), only the status badge (and phone rotate alert if portrait) is shown
        if self.hud_mode == 1:
            if phone_portrait_warning:
                self._draw_phone_orientation_pill(frame, fh - 6, now)
            return frame

        # =====================================================================
        # TOP LEFT PILL: BRANDING & CAMERA PROFILE
        # =====================================================================
        left_w, left_h = min(260, max(200, fw - right_w - 48)), 44
        left_x, left_y = 16, 14
        draw_rounded_glass_pill(frame, left_x, left_y, left_w, left_h, radius=12, bg_color=COLOR_GLASS_BG, alpha=0.74, border_color=COLOR_GLASS_BORDER)

        # PlayStation Blue accent orb
        orb_x, orb_y = left_x + 18, left_y + 22
        cv2.circle(frame, (orb_x, orb_y), 7, (255, 120, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, (orb_x, orb_y), 9, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(frame, "LEGACY PSCAM SENSOR", (left_x + 36, left_y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.44, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        mode_tags = {1: "[1P SOLO]", 2: "[2P DUO]", 3: "[3P TRIO]", 4: "[4P SQUAD]"}
        mode_tag = mode_tags.get(max_players, f"[{max_players}P]")
        cam_sub = f"{camera_info_str} {mode_tag}"
        if len(cam_sub) > 30 and left_w < 260:
            cam_sub = cam_sub[:28] + ".."
        cv2.putText(frame, cam_sub, (left_x + 36, left_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        # =====================================================================
        # BOTTOM CENTER PILL: CONSOLE SHORTCUT BADGES
        # =====================================================================
        bot_w, bot_h = min(fw - 24, 560), 32
        bot_x = (fw - bot_w) // 2
        bot_y = max(60, fh - bot_h - 12)
        draw_rounded_glass_pill(frame, bot_x, bot_y, bot_w, bot_h, radius=10, bg_color=COLOR_GLASS_BG, alpha=0.78, border_color=COLOR_GLASS_BORDER)

        controls_text = "[C] Calibrate  |  [O] Rotate  |  [D] Debug  |  [H] HUD  |  [P] PiP  |  [Q] Exit"
        t_sz = cv2.getTextSize(controls_text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0]
        tx = bot_x + (bot_w - t_sz[0]) // 2
        cv2.putText(frame, controls_text, (tx, bot_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (225, 230, 240), 1, cv2.LINE_AA)

        # =====================================================================
        # PHONE CAMERA PORTRAIT NOTIFICATION PILL (Directly above controls bar)
        # =====================================================================
        if phone_portrait_warning:
            self._draw_phone_orientation_pill(frame, bot_y, now)

        return frame

    def draw_controller_hud(
        self,
        frame: np.ndarray,
        controller_name: str = "DualShock 4",
        conn_type: str = "Bluetooth",
        hand: str = "right",
        sens: float = 1.0,
        sample_rate_hz: float = 0.0,
        battery_pct: int = 0,
        is_charging: bool = False,
        is_connected: bool = True,
        imu_frozen: bool = False,
        psmove_status: str = "Waiting for Game...",
        psmove_connected: bool = False,
        sphere_rgb: Tuple[int, int, int] = (0, 67, 156),
        tot_g: float = 1.0,
        action_toast: Optional[str] = None,
        accel_axes: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        gyro_axes: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Renders the modern PlayStation floating glass pill HUD for the controller tracking session.
        Matches the layout, typography, glass pill badges, and aesthetic of the webcam tracking UI.
        Features sleek 6-axis IMU/gyro telemetry bars and non-pulsating motion force indicator.
        """
        now = time.time()
        fh, fw = frame.shape[:2]

        # Draw temporary mode switch toast notification if active
        if now - self._last_mode_switch_time < 1.6 and self._mode_switch_text:
            toast_w, toast_h = 290, 34
            tx = (fw - toast_w) // 2
            ty = max(70, fh // 2 - 17)
            draw_rounded_glass_pill(frame, tx, ty, toast_w, toast_h, radius=8, bg_color=(15, 20, 30), alpha=0.88, border_color=(0, 220, 255))
            cv2.putText(frame, self._mode_switch_text, (tx + 18, ty + 23), cv2.FONT_HERSHEY_DUPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # Mode 2: Off / clean canvas
        if self.hud_mode == 2:
            return frame

        # =====================================================================
        # TOP RIGHT PILL: POLLING RATE & BATTERY TELEMETRY (Only in Full HUD)
        # =====================================================================
        right_w, right_h = 246, 44
        right_x, right_y = fw - right_w - 16, 14
        if self.hud_mode == 0:
            draw_rounded_glass_pill(
                frame, right_x, right_y, right_w, right_h,
                radius=12, bg_color=COLOR_GLASS_BG, alpha=0.74, border_color=COLOR_GLASS_BORDER
            )

            # Polling status dot
            dot_color = COLOR_STATUS_OK if (is_connected and not imu_frozen) else COLOR_STATUS_WAIT
            ipc_dot_x, ipc_dot_y = right_x + 18, right_y + 22
            cv2.circle(frame, (ipc_dot_x, ipc_dot_y), 4, dot_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (ipc_dot_x, ipc_dot_y), 6, dot_color, 1, cv2.LINE_AA)

            if is_connected:
                chg_str = " [CHG]" if is_charging else ""
                telemetry_text = f"POLL: {sample_rate_hz:.0f} HZ  |  BATT: {battery_pct}%{chg_str}"
            else:
                telemetry_text = "POLL: -- HZ  |  BATT: --"
            cv2.putText(frame, telemetry_text, (right_x + 32, right_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_NEON_CYAN, 1, cv2.LINE_AA)

            psmove_text = f"PS MOVE: {psmove_status}"
            pm_color = COLOR_STATUS_OK if psmove_connected else COLOR_TEXT_DIM
            cv2.putText(frame, psmove_text, (right_x + 32, right_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, pm_color, 1, cv2.LINE_AA)

        # =====================================================================
        # RIGHT PILL (BELOW TELEMETRY): CONTROLLER TRACKING STATUS
        # =====================================================================
        if is_connected and not imu_frozen:
            status_text = "CONTROLLER ACTIVE"
            status_sub = f"Ready to Dance | Sens {sens:.2f}x"
            badge_color = COLOR_STATUS_OK
        elif is_connected and imu_frozen:
            status_text = "SENSOR IMU FROZEN"
            status_sub = "Connect via USB Cable"
            badge_color = (0, 140, 255)
        else:
            status_text = "SEARCHING CONTROLLER..."
            status_sub = "Press [R] to Reconnect"
            badge_color = COLOR_STATUS_WAIT

        status_w, status_h = 246, 44
        status_x = fw - status_w - 16
        status_y = 14 if self.hud_mode == 1 else (right_y + right_h + 8)
        draw_rounded_glass_pill(
            frame, status_x, status_y, status_w, status_h,
            radius=12, bg_color=COLOR_GLASS_BG, alpha=0.78, border_color=badge_color
        )

        pulse_r = int(5 + (math.sin(now * 4.0) + 1.0) * 1.5)
        dot_x, dot_y = status_x + 18, status_y + 22
        cv2.circle(frame, (dot_x, dot_y), pulse_r + 2, badge_color, 1, cv2.LINE_AA)
        cv2.circle(frame, (dot_x, dot_y), 4, badge_color, -1, cv2.LINE_AA)

        cv2.putText(frame, status_text, (status_x + 34, status_y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.42, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, status_sub, (status_x + 34, status_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        # In Minimalist Mode (hud_mode == 1), top left pill and bottom pill are hidden
        if self.hud_mode == 0:
            # =====================================================================
            # TOP LEFT PILL: BRANDING & CONTROLLER PROFILE
            # =====================================================================
            left_w, left_h = min(280, max(210, fw - right_w - 48)), 44
            left_x, left_y = 16, 14
            draw_rounded_glass_pill(
                frame, left_x, left_y, left_w, left_h,
                radius=12, bg_color=COLOR_GLASS_BG, alpha=0.74, border_color=COLOR_GLASS_BORDER
            )

            # PS Move sphere / Light Bar color accent orb (RGB -> BGR for OpenCV)
            sr, sg, sb = sphere_rgb if sphere_rgb else (0, 67, 156)
            orb_bgr = (int(sb), int(sg), int(sr))
            orb_x, orb_y = left_x + 18, left_y + 22
            cv2.circle(frame, (orb_x, orb_y), 7, orb_bgr, -1, cv2.LINE_AA)
            cv2.circle(frame, (orb_x, orb_y), 9, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.putText(frame, "LEGACY PSCAM SENSOR", (left_x + 36, left_y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.44, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            c_tag = f"{controller_name.upper()} [{conn_type.upper()}] | {hand.upper()} HAND"
            if len(c_tag) > 32 and left_w < 280:
                c_tag = c_tag[:30] + ".."
            cv2.putText(frame, c_tag, (left_x + 36, left_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        # =====================================================================
        # CENTER STAGE: MOTION FORCE (CLEAN & NON-PULSATING) & GYROSCOPE BARS
        # =====================================================================
        cx = fw // 2
        cy = 168

        if not is_connected:
            warn_w, warn_h = min(460, fw - 40), 62
            wx = (fw - warn_w) // 2
            wy = cy - warn_h // 2
            draw_rounded_glass_pill(
                frame, wx, wy, warn_w, warn_h,
                radius=12, bg_color=(24, 16, 20), alpha=0.88, border_color=COLOR_STATUS_WAIT
            )
            cv2.putText(frame, "[!] CONTROLLER NOT CONNECTED", (wx + 24, wy + 26), cv2.FONT_HERSHEY_DUPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            cv2.putText(frame, "Turn on controller or press [R] to search and reconnect", (wx + 24, wy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
        elif imu_frozen:
            warn_w, warn_h = min(480, fw - 40), 62
            wx = (fw - warn_w) // 2
            wy = cy - warn_h // 2
            draw_rounded_glass_pill(
                frame, wx, wy, warn_w, warn_h,
                radius=12, bg_color=(16, 20, 28), alpha=0.88, border_color=(0, 140, 255)
            )
            cv2.putText(frame, "[!] SENSOR IMU BLOCKED / FROZEN (0G)", (wx + 24, wy + 26), cv2.FONT_HERSHEY_DUPLEX, 0.46, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            cv2.putText(frame, "Generic Bluetooth driver blocked motion.", (wx + 24, wy + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
        else:
            # Clean Non-Pulsating Motion Force Circle (stable frosted glass disc)
            base_r = 44
            disc_w = base_r * 2
            cv2.circle(frame, (cx, cy), base_r + 3, (45, 55, 70), 1, cv2.LINE_AA)
            draw_rounded_glass_pill(
                frame, cx - base_r, cy - base_r, disc_w, disc_w,
                radius=base_r, bg_color=(16, 20, 28), alpha=0.74, border_color=(60, 75, 95)
            )

            g_str = f"{tot_g:.2f} G"
            t_sz = cv2.getTextSize(g_str, cv2.FONT_HERSHEY_DUPLEX, 0.58, 1)[0]
            gx = cx - t_sz[0] // 2
            gy = cy + 4
            cv2.putText(frame, g_str, (gx, gy), cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

            lbl_str = "MOTION FORCE"
            l_sz = cv2.getTextSize(lbl_str, cv2.FONT_HERSHEY_SIMPLEX, 0.28, 1)[0]
            cv2.putText(frame, lbl_str, (cx - l_sz[0] // 2, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.28, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

            # Modern Gyroscope & Accelerometer Telemetry Card (X, Y, Z bars)
            card_w = min(fw - 40, 470)
            card_h = 136
            card_x = (fw - card_w) // 2
            card_y = 224
            draw_rounded_glass_pill(
                frame, card_x, card_y, card_w, card_h,
                radius=12, bg_color=(15, 18, 25), alpha=0.76, border_color=(50, 60, 75)
            )

            # Card Header
            cv2.circle(frame, (card_x + 18, card_y + 16), 3, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, "GYROSCOPE & ACCELEROMETER TELEMETRY", (card_x + 28, card_y + 20), cv2.FONT_HERSHEY_DUPLEX, 0.35, (215, 225, 240), 1, cv2.LINE_AA)
            sens_txt = f"SENS: {sens:.2f}x"
            st_w = cv2.getTextSize(sens_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.31, 1)[0][0]
            cv2.putText(frame, sens_txt, (card_x + card_w - st_w - 18, card_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.31, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
            cv2.line(frame, (card_x + 14, card_y + 27), (card_x + card_w - 14, card_y + 27), (35, 42, 54), 1, cv2.LINE_AA)

            # 3 Axis Bars (X, Y, Z)
            ax_val, ay_val, az_val = accel_axes
            axes_data = [
                ("X: LATERAL", ax_val, (245, 225, 30)),   # Electric Cyan
                ("Y: VERTICAL", ay_val, (60, 195, 255)),  # PlayStation Warm Amber
                ("Z: FORWARD", az_val, (80, 220, 110)),   # Neon Emerald
            ]

            bx = card_x + 235
            hw = 110  # half-width for 220px total bar width

            for idx, (axis_lbl, val, col) in enumerate(axes_data):
                row_y = card_y + 38 + idx * 31

                # Axis label
                cv2.putText(frame, axis_lbl, (card_x + 18, row_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.31, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

                # Track background with center 0G tick
                cv2.rectangle(frame, (bx - hw, row_y + 3), (bx + hw, row_y + 13), (24, 28, 36), -1)
                cv2.rectangle(frame, (bx - hw, row_y + 3), (bx + hw, row_y + 13), (48, 56, 70), 1, cv2.LINE_AA)
                cv2.line(frame, (bx, row_y + 1), (bx, row_y + 15), (110, 120, 135), 1, cv2.LINE_AA)

                # Active bar fill (scaled to +/- 3.0 G)
                fill_len = int(max(-hw, min(hw, (val / 3.0) * hw)))
                if fill_len > 0:
                    cv2.rectangle(frame, (bx, row_y + 4), (bx + fill_len, row_y + 12), col, -1)
                elif fill_len < 0:
                    cv2.rectangle(frame, (bx + fill_len, row_y + 4), (bx, row_y + 12), col, -1)

                # Value readout on the right
                val_str = f"{val:+.2f} G"
                cv2.putText(frame, val_str, (card_x + card_w - 74, row_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (240, 240, 245), 1, cv2.LINE_AA)

        # =====================================================================
        # BOTTOM CENTER PILL: SHORTCUTS BAR
        # =====================================================================
        bot_w, bot_h = min(fw - 32, 510), 32
        bot_x = (fw - bot_w) // 2
        bot_y = max(60, fh - bot_h - 12)
        if self.hud_mode == 0:
            draw_rounded_glass_pill(
                frame, bot_x, bot_y, bot_w, bot_h,
                radius=10, bg_color=COLOR_GLASS_BG, alpha=0.78, border_color=COLOR_GLASS_BORDER
            )

            controls_text = "[Q/ESC] Exit  |  [R] Reconnect  |  [H] Cycle HUD"
            t_sz = cv2.getTextSize(controls_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
            tx = bot_x + (bot_w - t_sz[0]) // 2
            cv2.putText(frame, controls_text, (tx, bot_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 230, 240), 1, cv2.LINE_AA)

        # =====================================================================
        # PS MOVE BUTTON MAPPING PILL (Directly above keyboard commands bar)
        # =====================================================================
        map_w, map_h = min(fw - 40, 440), 32
        map_x = (fw - map_w) // 2
        map_y = bot_y - map_h - 8
        draw_rounded_glass_pill(
            frame, map_x, map_y, map_w, map_h,
            radius=10, bg_color=COLOR_GLASS_BG, alpha=0.82, border_color=COLOR_GLASS_BORDER
        )
        m_text = "PS MOVE ZCM2  |  R2: Trigger  |  X/R1: Move  |  O: Back  |  Opt: Start"
        mt_sz = cv2.getTextSize(m_text, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)[0]
        cv2.putText(frame, m_text, (map_x + (map_w - mt_sz[0]) // 2, map_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

        # =====================================================================
        # ACTION TOAST (E.G. RECONNECTING, COACH SWITCH, CONFIRM)
        # =====================================================================
        if action_toast:
            toast_w, toast_h = 340, 36
            tx = (fw - toast_w) // 2
            ty = max(68, cy - 88)
            draw_rounded_glass_pill(frame, tx, ty, toast_w, toast_h, radius=8, bg_color=(15, 24, 34), alpha=0.92, border_color=(0, 225, 255))
            tt_sz = cv2.getTextSize(action_toast, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)[0]
            cv2.putText(frame, action_toast, (tx + (toast_w - tt_sz[0]) // 2, ty + 23), cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 235, 255), 1, cv2.LINE_AA)

        return frame
