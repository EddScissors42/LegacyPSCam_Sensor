"""
Interactive 4-Step Play Space Calibration Wizard — Legacy PSCam Sensor (Qt 6).

Full-window room setup view embedded in `root_stack` (index 2), matching the Legacy PSCam
Sensor PlayStation visual language (dark-blue to light-blue depth, pulsing white target
square + white vertical light beam on a 3D perspective floor grid, and Light/Dark cards):

  - Step 1 (Camera):     Live camera & angle check (PS-blue depth / RGB silhouette + checklist)
  - Step 2 (Clear Room): 'Step out of the room' with a 5-second countdown + subtle audio cue,
                         automatically advancing once the empty room is scanned
  - Step 3 (Floor Grid): 3-second dancer presence gate before lighting up the white beam, then
                         Left -> Right -> Front -> Back pulsing white squares on the 3D floor grid
  - Step 4 (Summary):    Review all measured room metrics and save to `room_calibration_cache`

Never writes to live game shared memory (`KinectBridge`) and never launches `KinectEmulator`.
"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from skalitz.kinematics.landmarks import KINECT_CONNECTIONS
from skalitz.kinematics.play_space_calibrator import (
    PlaySpaceCalibrator,
    PlaySpaceLiveStatus,
    PlaySpaceResult,
    compute_play_space_score,
)
from ui.theme import PALETTE, is_dark_mode
from ui.widgets import CardSectionHeader, SegmentedControl, SlidingStackedWidget


# =============================================================================
# LIGHTWEIGHT AUDIO CUES (WINDOWS STDLIB WINSOUND — ZERO BLOATWARE ASSETS)
# =============================================================================
def play_wizard_audio_cue(kind: str) -> None:
    """
    Plays a subtle, non-blocking tone cue for countdown ticks and step transitions.
    Uses Windows built-in `winsound.Beep` on a daemon thread (zero bundled audio files).
    Silently skipped on non-Windows or in headless/offscreen test runs.
    """
    if os.name != "nt" or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return

    patterns = {
        "tick": ((660, 65),),
        "ready": ((784, 85), (1046, 130)),
        "square_ok": ((932, 85),),
        "done": ((784, 80), (988, 80), (1175, 150)),
    }
    seq = patterns.get(kind)
    if not seq:
        return

    def _worker():
        try:
            import winsound
            for freq, dur_ms in seq:
                winsound.Beep(int(freq), int(dur_ms))
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True, name="WizardAudioCue").start()


# =============================================================================
# PLAYSTATION BLUE DEPTH LUT & PREVIEW RENDERING HELPERS
# =============================================================================
def _build_ps_blue_depth_lut() -> np.ndarray:
    """
    256x3 BGR lookup table mapping normalized closeness (0 = far, 255 = near)
    across a smooth PlayStation palette: deep navy -> PlayStation blue -> ice cyan-blue.
    """
    stops = [
        (0, (34, 16, 7)),       # #071022 deep midnight navy
        (64, (84, 34, 11)),     # #0B2254 dark PlayStation navy
        (140, (196, 94, 14)),   # #0E5EC4 rich PlayStation blue
        (205, (248, 178, 56)),  # #38B2F8 vibrant sky blue
        (255, (254, 240, 212)), # #D4F0FE bright ice blue
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for idx in range(len(stops) - 1):
        p0, c0 = stops[idx]
        p1, c1 = stops[idx + 1]
        span = max(1, p1 - p0)
        for v in range(p0, p1 + 1):
            t = (v - p0) / float(span)
            lut[v] = (
                int(round(c0[0] + (c1[0] - c0[0]) * t)),
                int(round(c0[1] + (c1[1] - c0[1]) * t)),
                int(round(c0[2] + (c1[2] - c0[2]) * t)),
            )
    return lut


_PS_BLUE_DEPTH_LUT = _build_ps_blue_depth_lut()


def colorize_depth_ps_blue(
    depth_m: np.ndarray,
    z_near: float = 0.75,
    z_far: float = 3.80,
) -> np.ndarray:
    """Maps metric stereo depth (meters, 0 = invalid) to a PlayStation dark-blue -> light-blue BGR image."""
    valid = (depth_m > 0.0) & (depth_m >= z_near * 0.8) & (depth_m <= z_far * 1.15)
    norm = np.clip(1.0 - (depth_m - z_near) / max(0.1, (z_far - z_near)), 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    bgr = _PS_BLUE_DEPTH_LUT[idx]
    bgr[~valid] = (24, 12, 5)
    return bgr


def render_wizard_preview_bgr(
    frame_bgr: np.ndarray,
    *,
    depth_m: Optional[np.ndarray] = None,
    use_depth_view: bool = False,
    player=None,
    floor_y_norm: Optional[float] = None,
    out_w: int = 640,
    out_h: int = 400,
) -> np.ndarray:
    """
    Renders a clean mirrored BGR preview matching the Legacy PSCam visual style:
    - PS4 Camera Depth view: PlayStation dark-blue -> light-blue depth map + crisp skeleton + floor line.
    - RGB / Webcam view: mirrored camera frame + translucent blue silhouette + crisp skeleton + floor line.
    """
    fh, fw = frame_bgr.shape[:2]
    if use_depth_view and depth_m is not None and depth_m.size > 0:
        heat = cv2.flip(colorize_depth_ps_blue(depth_m), 1)
        canvas = cv2.resize(heat, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        if player is not None and getattr(player, "body_mask", None) is not None:
            m = cv2.flip(player.body_mask, 1)
            m_res = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
            person_px = m_res >= 64
            if np.any(person_px):
                tint = np.array([252, 224, 155], dtype=np.float32)
                canvas[person_px] = np.clip(
                    canvas[person_px].astype(np.float32) * 0.68 + tint * 0.32, 0, 255
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    person_px.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    cv2.drawContours(canvas, contours, -1, (254, 232, 180), 2, cv2.LINE_AA)
    else:
        mirrored = cv2.flip(frame_bgr, 1)
        canvas = cv2.resize(mirrored, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        if player is not None and getattr(player, "body_mask", None) is not None:
            m = cv2.flip(player.body_mask, 1)
            m_res = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            person_px = m_res >= 96
            if np.any(person_px):
                sil_col = np.array([235, 165, 52], dtype=np.float32)
                canvas[person_px] = np.clip(
                    canvas[person_px].astype(np.float32) * 0.72 + sil_col * 0.28, 0, 255
                ).astype(np.uint8)
                contours, _ = cv2.findContours(
                    person_px.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    cv2.drawContours(canvas, contours, -1, (255, 200, 96), 2, cv2.LINE_AA)

    if floor_y_norm is not None and 0.55 <= floor_y_norm <= 0.99:
        fy = int(round(floor_y_norm * (out_h - 1)))
        for x0 in range(14, out_w - 14, 18):
            cv2.line(canvas, (x0, fy), (min(out_w - 14, x0 + 10), fy), (252, 224, 165), 1, cv2.LINE_AA)

    if player is not None and getattr(player, "pixel_joints", None):
        pj = player.pixel_joints
        sx = out_w / float(max(1, fw))
        sy = out_h / float(max(1, fh))

        def _pt(idx: int) -> Optional[Tuple[int, int, float]]:
            if idx < len(pj):
                px, py, conf = pj[idx]
                if math.isfinite(px) and math.isfinite(py) and conf > 0.20:
                    return (int(round((fw - 1 - px) * sx)), int(round(py * sy)), float(conf))
            return None

        for a, b in KINECT_CONNECTIONS:
            pa, pb = _pt(a), _pt(b)
            if pa is not None and pb is not None:
                cv2.line(canvas, pa[:2], pb[:2], (14, 24, 48), 5, cv2.LINE_AA)
                cv2.line(canvas, pa[:2], pb[:2], (255, 244, 225), 2, cv2.LINE_AA)
        for j in range(len(pj)):
            p = _pt(j)
            if p is not None:
                cv2.circle(canvas, p[:2], 5, (14, 24, 48), -1, cv2.LINE_AA)
                cv2.circle(canvas, p[:2], 3, (255, 255, 255), -1, cv2.LINE_AA)

    return canvas


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


# =============================================================================
# STEP 2 STAGE: "STEP OUT OF THE ROOM" 5-SECOND COUNTDOWN STAGE
# =============================================================================
class ClearRoomStage(QWidget):
    """
    Console-style empty-room countdown stage painted with QPainter:
    - PlayStation deep-navy -> royal-blue backdrop
    - Prominent 'STEP OUT OF THE ROOM' heading and live status hint
    - Luminous circular 5-second countdown ring (white/sky-blue)
    - Mirrored mini-PiP in the bottom-right corner so the user can confirm they stepped out
    """

    def __init__(self, font_heading: str = "Segoe UI", font_body: str = "Segoe UI", parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.setMinimumSize(520, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._room_clear: bool = False
        self._countdown_int: int = 3
        self._progress: float = 0.0
        self._hint: str = "Step completely out of the camera's view (3s scan)."
        self._pip_pixmap: Optional[QPixmap] = None
        self._t0: float = time.perf_counter()

    def set_state(
        self,
        *,
        room_clear: bool,
        countdown_int: int,
        progress: float,
        hint: str,
        pip_pixmap: Optional[QPixmap],
    ) -> None:
        self._room_clear = bool(room_clear)
        self._countdown_int = max(0, int(countdown_int))
        self._progress = max(0.0, min(1.0, float(progress)))
        self._hint = hint
        if pip_pixmap is not None and not pip_pixmap.isNull():
            self._pip_pixmap = pip_pixmap
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        stage_rect = QRectF(0.0, 0.0, w, h)
        clip = QPainterPath()
        clip.addRoundedRect(stage_rect.adjusted(0.5, 0.5, -0.5, -0.5), 14.0, 14.0)
        painter.setClipPath(clip)

        bg_grad = QRadialGradient(QPointF(w * 0.5, h * 0.52), max(w, h) * 0.72)
        bg_grad.setColorAt(0.0, QColor("#123468"))
        bg_grad.setColorAt(0.55, QColor("#091B3A"))
        bg_grad.setColorAt(1.0, QColor("#040B18"))
        painter.fillRect(stage_rect, bg_grad)

        now = time.perf_counter() - self._t0
        pulse = 0.5 + 0.5 * math.sin(now * 3.8)

        # Header & instruction
        painter.setPen(QColor(186, 230, 253, 215))
        painter.setFont(QFont(self.font_heading, 10, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(24.0, 22.0, w - 48.0, 22.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "STEP 2 OF 4  •  EMPTY ROOM SCAN",
        )

        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont(self.font_heading, 24, QFont.Weight.Bold))
        painter.drawText(
            QRectF(24.0, 48.0, w - 48.0, 40.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "Step out of the room.",
        )

        painter.setPen(QColor(219, 234, 254, 225))
        painter.setFont(QFont(self.font_body, 11.5))
        painter.drawText(
            QRectF(40.0, 92.0, w - 80.0, 28.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._hint,
        )

        # Central luminous countdown ring
        cx, cy = w * 0.5, h * 0.58
        radius = min(w, h) * 0.21
        ring_rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)

        # Soft halo behind countdown ring
        halo = QRadialGradient(QPointF(cx, cy), radius * 1.65)
        halo_a = int(85 + 45 * pulse) if self._room_clear else int(35 + 20 * pulse)
        halo.setColorAt(0.0, QColor(186, 230, 253, halo_a))
        halo.setColorAt(1.0, QColor(186, 230, 253, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy), radius * 1.65, radius * 1.65)

        # Track ring
        painter.setPen(QPen(QColor(96, 165, 250, 90), 8.0))
        painter.setBrush(QColor(7, 22, 48, 195))
        painter.drawEllipse(ring_rect)

        # Progress arc (clockwise from 12 o'clock)
        if self._progress > 0.005:
            arc_pen = QPen(QColor("#FFFFFF") if self._room_clear else QColor("#38BDF8"), 8.0)
            arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawArc(ring_rect, 90 * 16, -int(round(self._progress * 360.0 * 16.0)))

        # Big countdown number (or 'WAIT' if someone is still in the room)
        painter.setPen(QColor("#FFFFFF") if self._room_clear else QColor(186, 230, 253, 210))
        if self._room_clear:
            painter.setFont(QFont(self.font_heading, 44, QFont.Weight.Bold))
            center_txt = str(max(1, self._countdown_int)) if self._progress < 0.999 else "✓"
        else:
            painter.setFont(QFont(self.font_heading, 17, QFont.Weight.Bold))
            center_txt = "CLEAR VIEW"
        painter.drawText(ring_rect, Qt.AlignmentFlag.AlignCenter, center_txt)

        # Mini-PiP in bottom-right corner
        if self._pip_pixmap is not None and not self._pip_pixmap.isNull():
            pip_w, pip_h = 188.0, 116.0
            pip_rect = QRectF(w - pip_w - 18.0, h - pip_h - 18.0, pip_w, pip_h)
            pip_clip = QPainterPath()
            pip_clip.addRoundedRect(pip_rect, 10.0, 10.0)
            painter.save()
            painter.setClipPath(pip_clip)
            painter.drawPixmap(pip_rect.toRect(), self._pip_pixmap)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 165), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pip_rect, 10.0, 10.0)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(96, 165, 250, 70), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(stage_rect.adjusted(0.5, 0.5, -0.5, -0.5), 14.0, 14.0)
        painter.end()


# =============================================================================
# STEP 3 STAGE: 3D PERSPECTIVE FLOOR GRID + 3S ENTRY GATE + WHITE BEAM & SQUARE
# =============================================================================
class PlaySpaceGridStage(QWidget):
    """
    Console-inspired 3D perspective floor grid painted at 60 FPS with QPainter:
    - Deep PlayStation navy -> soft royal-blue backdrop
    - 5x3 perspective floor grid (dark blue tiles with light-blue grid lines)
    - 3-second entry presence gate before activating the white beam & pulsing white target
    - Pulsing pure-white target square (Left -> Right -> Front -> Back)
    - Vertical white light beam + soft floor glow tracking the dancer live in (X, Z)
    - Smooth progress bar underneath + mirrored mini-PiP in the bottom-right corner
    """

    GRID_COLS = 5
    GRID_ROWS = 3

    def __init__(self, font_heading: str = "Segoe UI", font_body: str = "Segoe UI", parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.setMinimumSize(520, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._title_text: str = "Step back into the play space."
        self._hint_text: str = "Hold steady for 2 seconds to start."
        self._step_badge: str = "STEP 3 OF 4  •  WAITING FOR PLAYER"
        self._beam_active: bool = False
        self._grid_cols: int = self.GRID_COLS
        self._grid_rows: int = self.GRID_ROWS
        self._target_col: int = 1
        self._target_row: int = 1
        self._player_nx: float = 0.5
        self._player_nx_smooth: float = 0.5
        self._player_z_norm: float = 0.5
        self._player_z_smooth: float = 0.5
        self._tracked: bool = False
        self._in_target: bool = False
        self._progress: float = 0.0
        self._pip_pixmap: Optional[QPixmap] = None
        self._t0: float = time.perf_counter()

    def set_state(
        self,
        *,
        title: str,
        hint: str,
        step_badge: str,
        beam_active: bool,
        target_col: int,
        target_row: int,
        player_nx: float,
        player_z_norm: float,
        tracked: bool,
        in_target: bool,
        progress: float,
        pip_pixmap: Optional[QPixmap],
        grid_cols: Optional[int] = None,
        grid_rows: Optional[int] = None,
    ) -> None:
        self._title_text = title
        self._hint_text = hint
        self._step_badge = step_badge
        self._beam_active = bool(beam_active)
        if grid_cols is not None:
            self._grid_cols = max(3, min(7, int(grid_cols)))
        if grid_rows is not None:
            self._grid_rows = max(2, min(5, int(grid_rows)))
        self._target_col = max(0, min(self._grid_cols - 1, int(target_col)))
        self._target_row = max(0, min(self._grid_rows - 1, int(target_row)))
        self._player_nx = max(0.05, min(0.95, float(player_nx)))
        self._player_z_norm = max(0.10, min(0.90, float(player_z_norm)))
        self._tracked = bool(tracked)
        self._in_target = bool(in_target)
        self._progress = max(0.0, min(1.0, float(progress)))
        if pip_pixmap is not None and not pip_pixmap.isNull():
            self._pip_pixmap = pip_pixmap
        self._player_nx_smooth += 0.24 * (self._player_nx - self._player_nx_smooth)
        self._player_z_smooth += 0.20 * (self._player_z_norm - self._player_z_smooth)
        self.update()

    def _project_floor_point(self, u: float, v: float, rect: QRectF) -> QPointF:
        cx = rect.center().x()
        top_y = rect.top() + rect.height() * 0.54
        bot_y = rect.top() + rect.height() * 0.80
        top_w = min(rect.width() * 0.44, 420.0)
        bot_w = min(rect.width() * 0.68, 650.0)
        vp = v ** 1.18
        y = top_y + (bot_y - top_y) * vp
        half_w = 0.5 * (top_w + (bot_w - top_w) * vp)
        x = cx + (u - 0.5) * 2.0 * half_w
        return QPointF(x, y)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        stage_rect = QRectF(0.0, 0.0, w, h)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(stage_rect.adjusted(0.5, 0.5, -0.5, -0.5), 14.0, 14.0)
        painter.setClipPath(clip_path)

        # 1. PlayStation Deep-Navy -> Royal-Blue Radial Stage Backdrop
        bg_grad = QRadialGradient(QPointF(w * 0.5, h * 0.64), max(w, h) * 0.72)
        bg_grad.setColorAt(0.0, QColor("#123468"))
        bg_grad.setColorAt(0.52, QColor("#091B3A"))
        bg_grad.setColorAt(1.0, QColor("#040B18"))
        painter.fillRect(stage_rect, bg_grad)

        hor_grad = QLinearGradient(0.0, h * 0.38, 0.0, h * 0.62)
        hor_grad.setColorAt(0.0, QColor(56, 189, 248, 0))
        hor_grad.setColorAt(0.55, QColor(56, 189, 248, 28))
        hor_grad.setColorAt(1.0, QColor(56, 189, 248, 0))
        painter.fillRect(QRectF(0.0, h * 0.38, w, h * 0.24), hor_grad)

        now = time.perf_counter() - self._t0
        pulse = 0.5 + 0.5 * math.sin(now * 4.4)

        # 2. Adaptive Perspective Floor Grid (3x3 Compact, 5x3 Standard, or 5x4 Wide)
        cols = self._grid_cols
        rows = self._grid_rows
        center_c = cols // 2
        center_r = rows // 2
        active_col = int(max(0, min(cols - 1, math.floor(self._player_nx_smooth * cols))))
        active_row = int(max(0, min(rows - 1, math.floor(self._player_z_smooth * rows))))

        for r in range(rows):
            v0 = r / float(rows)
            v1 = (r + 1) / float(rows)
            for c in range(cols):
                u0 = c / float(cols)
                u1 = (c + 1) / float(cols)
                gap_u = 0.008
                gap_v = 0.025
                poly = QPolygonF(
                    [
                        self._project_floor_point(u0 + gap_u, v0 + gap_v, stage_rect),
                        self._project_floor_point(u1 - gap_u, v0 + gap_v, stage_rect),
                        self._project_floor_point(u1 - gap_u, v1 - gap_v, stage_rect),
                        self._project_floor_point(u0 + gap_u, v1 - gap_v, stage_rect),
                    ]
                )

                is_target = (self._beam_active and c == self._target_col and r == self._target_row)
                is_entry_center = ((not self._beam_active) and c == center_c and r == center_r)
                is_player_tile = (self._beam_active and self._tracked and c == active_col and r == active_row)

                if is_target:
                    glow_alpha = int(75 + 55 * pulse)
                    painter.setPen(QPen(QColor(186, 230, 253, glow_alpha), 5.0))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPolygon(poly)

                    fill_alpha = int(205 + 50 * pulse) if not self._in_target else 255
                    painter.setPen(QPen(QColor(255, 255, 255, 255), 2.0))
                    painter.setBrush(QColor(255, 255, 255, fill_alpha))
                    painter.drawPolygon(poly)
                elif is_entry_center:
                    # Subtle center indicator while waiting 3s for player entry (no white beam yet)
                    painter.setPen(QPen(QColor(186, 230, 253, int(130 + 70 * pulse)), 1.6))
                    painter.setBrush(QColor(56, 189, 248, int(45 + 30 * pulse)))
                    painter.drawPolygon(poly)
                elif is_player_tile:
                    painter.setPen(QPen(QColor(147, 197, 253, 210), 1.6))
                    painter.setBrush(QColor(56, 189, 248, 95))
                    painter.drawPolygon(poly)
                else:
                    painter.setPen(QPen(QColor(96, 165, 250, 95), 1.1))
                    painter.setBrush(QColor(11, 34, 72, 165))
                    painter.drawPolygon(poly)

        # 3. Vertical White Light Beam (activates ONLY after the 3-second presence gate!)
        if self._beam_active:
            beam_u = self._player_nx_smooth if self._tracked else 0.5
            beam_v = self._player_z_smooth if self._tracked else 0.5
            foot_pt = self._project_floor_point(beam_u, beam_v, stage_rect)
            beam_opacity = 1.0 if self._tracked else 0.35

            halo_rx = 54.0 + (10.0 * pulse if self._in_target else 0.0)
            halo_ry = 18.0
            halo_grad = QRadialGradient(foot_pt, halo_rx)
            halo_grad.setColorAt(0.0, QColor(255, 255, 255, int(190 * beam_opacity)))
            halo_grad.setColorAt(0.45, QColor(219, 234, 254, int(95 * beam_opacity)))
            halo_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo_grad)
            painter.drawEllipse(foot_pt, halo_rx, halo_ry)

            outer_half = 38.0
            beam_rect = QRectF(foot_pt.x() - outer_half, 0.0, outer_half * 2.0, foot_pt.y() + 6.0)
            h_grad = QLinearGradient(beam_rect.left(), 0.0, beam_rect.right(), 0.0)
            h_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            h_grad.setColorAt(0.32, QColor(224, 242, 254, int(55 * beam_opacity)))
            h_grad.setColorAt(0.50, QColor(255, 255, 255, int(185 * beam_opacity)))
            h_grad.setColorAt(0.68, QColor(224, 242, 254, int(55 * beam_opacity)))
            h_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setBrush(h_grad)
            painter.drawRect(beam_rect)

            core_half = 11.0
            core_rect = QRectF(foot_pt.x() - core_half, 0.0, core_half * 2.0, foot_pt.y())
            core_grad = QLinearGradient(core_rect.left(), 0.0, core_rect.right(), 0.0)
            core_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
            core_grad.setColorAt(0.5, QColor(255, 255, 255, int(230 * beam_opacity)))
            core_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setBrush(core_grad)
            painter.drawRect(core_rect)

        # 4. Top Heading, Step Badge & Dynamic Guidance
        painter.setPen(QColor(186, 230, 253, 215))
        painter.setFont(QFont(self.font_heading, 10, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(24.0, 18.0, w - 48.0, 22.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._step_badge.upper(),
        )

        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont(self.font_heading, 22, QFont.Weight.Bold))
        painter.drawText(
            QRectF(24.0, 42.0, w - 48.0, 38.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._title_text,
        )

        painter.setPen(QColor(219, 234, 254, 225))
        painter.setFont(QFont(self.font_body, 11))
        painter.drawText(
            QRectF(24.0, 82.0, w - 48.0, 24.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            self._hint_text,
        )

        # 5. Progress Bar Directly Under the Floor Grid
        bar_w = min(w * 0.48, 430.0)
        bar_h = 10.0
        bar_x = (w - bar_w) * 0.5
        bar_y = h * 0.855
        bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)

        painter.setPen(QPen(QColor(147, 197, 253, 90), 1.0))
        painter.setBrush(QColor(10, 26, 56, 210))
        painter.drawRoundedRect(bar_rect, 5.0, 5.0)

        if self._progress > 0.005:
            fill_w = max(10.0, bar_w * self._progress)
            fill_rect = QRectF(bar_x, bar_y, min(bar_w, fill_w), bar_h)
            p_grad = QLinearGradient(fill_rect.left(), 0.0, fill_rect.right(), 0.0)
            p_grad.setColorAt(0.0, QColor("#38BDF8"))
            p_grad.setColorAt(1.0, QColor("#FFFFFF"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(p_grad)
            painter.drawRoundedRect(fill_rect, 5.0, 5.0)

        # 6. Mirrored Mini-PiP in the Bottom-Right Corner
        if self._pip_pixmap is not None and not self._pip_pixmap.isNull():
            pip_w, pip_h = 188.0, 116.0
            pip_rect = QRectF(w - pip_w - 18.0, h - pip_h - 18.0, pip_w, pip_h)
            pip_clip = QPainterPath()
            pip_clip.addRoundedRect(pip_rect, 10.0, 10.0)
            painter.save()
            painter.setClipPath(pip_clip)
            painter.drawPixmap(pip_rect.toRect(), self._pip_pixmap)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 165), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(pip_rect, 10.0, 10.0)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(96, 165, 250, 70), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(stage_rect.adjusted(0.5, 0.5, -0.5, -0.5), 14.0, 14.0)
        painter.end()


# =============================================================================
# BACKGROUND CAPTURE + TRACKER WORKER (NEVER TOUCHES GAME SHARED MEMORY)
# =============================================================================
class _WizardCameraWorker:
    """
    Runs camera capture, SkalitzTracker (1P), and optional PS4 stereo depth on a background
    daemon thread so the Qt 6 wizard UI stays smooth at 60 FPS and cleanly releases hardware.
    """

    def __init__(
        self,
        *,
        cfg: Dict,
        camera_mode: str,
        camera_index: int,
        preset_str: str,
        prewarmed_camera=None,
    ) -> None:
        self.cfg = dict(cfg)
        self.camera_mode = str(camera_mode or "webcam").strip().lower()
        self.is_pscam = self.camera_mode == "pscam"
        self.camera_index = int(camera_index)
        self.preset_str = preset_str
        self._prewarmed = prewarmed_camera

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

        self.state: str = "connecting"
        self.error_msg: str = ""
        self.latest_snapshot: Optional[Dict[str, object]] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="PlaySpaceWizardWorker")
        self._thread.start()

    def stop(self, timeout: float = 4.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=timeout)
        self._thread = None

    def get_snapshot(self) -> Tuple[str, str, Optional[Dict[str, object]]]:
        with self._lock:
            return self.state, self.error_msg, self.latest_snapshot

    def _run(self) -> None:
        camera = None
        tracker = None
        try:
            from sensor.camera_capture import LatestFrameCamera
            from sensor.camera_manager import CameraManager
            from sensor.config_manager import parse_preset
            from skalitz.engine.tracker import SkalitzTracker
            from skalitz.vision.stereo_matcher import geometric_stereo_eye

            w, h, fps = parse_preset(self.preset_str)
            orient = int(self.cfg.get("camera_orientation", 0) or 0)
            ps4_eye = str(self.cfg.get("ps4_eye", "right") or "right").strip().lower()
            ps4_backend_mode = str(self.cfg.get("ps4_camera_backend", "native") or "native").strip().lower()
            anti_blur = bool(self.cfg.get("anti_motion_blur_enabled", True))
            shutter_ev = int(self.cfg.get("shutter_exposure_ev", -7))

            pre = self._prewarmed
            self._prewarmed = None
            if (
                pre is not None
                and getattr(pre, "running", False)
                and getattr(pre, "is_compatible", lambda **k: False)(
                    camera_index=self.camera_index,
                    target_w=w,
                    target_h=h,
                    target_fps=fps,
                    is_pscam=self.is_pscam,
                    orientation=orient,
                    ps4_eye=ps4_eye,
                    ps4_backend_mode=ps4_backend_mode,
                    is_phone_cam=False,
                    anti_motion_blur=anti_blur,
                    shutter_exposure_ev=shutter_ev,
                )
            ):
                camera = pre
                camera.activate_live()
            else:
                if pre is not None:
                    try:
                        pre.release()
                    except Exception:
                        pass
                if self.is_pscam and ps4_backend_mode != "pscam4win":
                    CameraManager.initialize_ps4_camera()
                camera = LatestFrameCamera(
                    camera_index=self.camera_index,
                    target_w=w,
                    target_h=h,
                    target_fps=fps,
                    is_pscam=self.is_pscam,
                    orientation=orient,
                    ps4_eye=ps4_eye,
                    ps4_backend_mode=ps4_backend_mode,
                    is_phone_cam=False,
                    anti_motion_blur=anti_blur,
                    shutter_exposure_ev=shutter_ev,
                )

            wiz_cfg = dict(self.cfg)
            wiz_cfg["camera_mode"] = self.camera_mode
            wiz_cfg["max_players"] = 1
            tracker = SkalitzTracker(
                cfg=wiz_cfg,
                max_players=1,
                target_height_m=float(wiz_cfg.get("target_height_m", 1.75)),
            )
            tracker.stereo_mode = "sparse_metric" if self.is_pscam else "disabled"

            with self._lock:
                self.state = "running"

            last_depth_m = None
            last_depth_med = None
            depth_tick = 0
            last_ts = time.perf_counter()

            while not self._stop.is_set():
                if self.is_pscam and hasattr(camera, "read_synced"):
                    ret, frame, secondary, _fps = camera.read_synced(only_new=True)
                else:
                    ret, frame, _fps = camera.read(only_new=True)
                    secondary = None

                if not ret or frame is None:
                    wait_fn = getattr(camera, "wait_for_new_frame", None)
                    if wait_fn is not None:
                        wait_fn(0.02)
                    else:
                        time.sleep(0.008)
                    continue

                now = time.perf_counter()
                dt = max(0.004, min(0.15, now - last_ts))
                last_ts = now

                luma = float(frame[::16, ::16].mean())
                kwargs = {}
                if self.is_pscam and secondary is not None:
                    kwargs = {"frame_left": secondary, "primary_eye": ps4_eye}
                multi = tracker.process_frame_multi(frame, **kwargs)
                player = multi.primary_player

                if self.is_pscam and secondary is not None and (depth_tick % 4 == 0):
                    st_eye = geometric_stereo_eye(ps4_eye, orient)
                    se = getattr(tracker, "stereo_engine", None)
                    if se is not None and st_eye is not None:
                        try:
                            fh, fw = frame.shape[:2]
                            se.calibrator.update_resolution(fw, fh)
                            small_pri = cv2.resize(frame[:, :, 1], (160, 100), interpolation=cv2.INTER_AREA)
                            small_sec = cv2.resize(secondary, (160, 100), interpolation=cv2.INTER_AREA)
                            fx_s = se.calibrator.fx * (160.0 / float(se.calibrator.current_w or 1280))
                            if st_eye == "left":
                                last_depth_m = se._compute_depth_map_from_small(
                                    small_pri, small_sec, fx_small=fx_s, align_to_right=False
                                )
                            else:
                                last_depth_m = se._compute_depth_map_from_small(
                                    small_sec, small_pri, fx_small=fx_s, align_to_right=True
                                )
                            if last_depth_m is not None:
                                valid_d = last_depth_m[(last_depth_m >= 0.7) & (last_depth_m <= 5.5)]
                                last_depth_med = float(np.median(valid_d)) if valid_d.size >= 80 else None
                        except Exception:
                            pass
                depth_tick += 1

                slot0 = tracker.slots[0]
                cal = slot0.calibrator
                stereo_z = getattr(cal, "stereo_baseline_z", None)
                floor_y = getattr(slot0.body_cache, "floor_y_norm", None)
                pitch_deg = float(getattr(cal, "camera_pitch_deg", 0.0) or 0.0)

                snap = {
                    "frame": frame,
                    "depth_m": last_depth_m,
                    "empty_depth_med": last_depth_med,
                    "player": player,
                    "tracked": bool(player is not None and getattr(player, "tracked", False)),
                    "luma": luma,
                    "stereo_z": stereo_z,
                    "floor_y": floor_y,
                    "pitch_deg": pitch_deg,
                    "dt": dt,
                    "ts": now,
                }
                with self._lock:
                    self.latest_snapshot = snap

        except Exception as exc:
            with self._lock:
                self.state = "error"
                self.error_msg = str(exc)
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    pass
            if tracker is not None:
                try:
                    tracker.close()
                except Exception:
                    pass
            with self._lock:
                if self.state != "error":
                    self.state = "stopped"


# =============================================================================
# FULL-WINDOW 4-STEP PLAY SPACE CALIBRATION WIZARD PAGE (root_stack index 2)
# =============================================================================
class PlaySpaceWizardPage(QWidget):
    """
    4-step full-window Play Space Calibration view embedded inside LegacySensorQtGUI's root_stack:
      - Step 0: Camera & Angle Check (PS-blue depth / RGB silhouette + live checklist)
      - Step 1: Clear Room ('Step out of the room' 5-second countdown + audio cue -> auto-advance)
      - Step 2: Floor Grid (3s presence gate -> white beam + Left -> Right -> Front -> Back white squares)
      - Step 3: Summary & Save to `room_calibration_cache`
    """

    STEP_TITLES = ("1  Camera", "2  Clear Room", "3  Floor Grid", "4  Summary")

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_saved: Optional[Callable[[str, PlaySpaceResult], None]] = None,
        on_back: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_saved = on_saved
        self._on_back = on_back

        self.active_step: int = 0
        self._room_key: str = "webcam:0"
        self._camera_label: str = "Camera"
        self._is_pscam: bool = False
        self._use_depth_view: bool = False
        self._calibrator = PlaySpaceCalibrator(is_pscam=False)
        self._result: Optional[PlaySpaceResult] = None
        self._worker: Optional[_WizardCameraWorker] = None
        self._last_snap_ts: float = -1.0
        self._last_tick_perf: float = time.perf_counter()

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(33)
        self._tick_timer.timeout.connect(self._on_tick)

        self.setObjectName("playSpaceWizardPage")
        self._build_ui()
        self.refresh_theme()

    # ------------------------------------------------------------------ build
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 20, 28, 18)
        outer.setSpacing(12)

        top_nav = QHBoxLayout()
        top_nav.setContentsMargins(0, 0, 0, 2)
        top_nav.setSpacing(8)
        top_nav.addStretch()

        self._step_pills: list[QLabel] = []
        for title in self.STEP_TITLES:
            pill = QLabel(title, self)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill.setFixedHeight(34)
            pill.setMinimumWidth(116)
            top_nav.addWidget(pill)
            self._step_pills.append(pill)

        top_nav.addStretch()
        outer.addLayout(top_nav)

        self.top_sep = QFrame(self)
        self.top_sep.setFrameShape(QFrame.Shape.HLine)
        outer.addWidget(self.top_sep)

        self.step_stack = SlidingStackedWidget(self)
        self.step_stack.addWidget(self._build_step0_check())
        self.step_stack.addWidget(self._build_step1_clear_room())
        self.step_stack.addWidget(self._build_step2_grid())
        self.step_stack.addWidget(self._build_step3_summary())
        outer.addWidget(self.step_stack, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        footer.setSpacing(10)

        self.btn_back = QPushButton("<", self)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.clicked.connect(self._handle_back_clicked)
        footer.addWidget(self.btn_back)

        self.lbl_footer_device = QLabel("Play Space Calibration", self)
        footer.addWidget(self.lbl_footer_device)
        footer.addStretch()
        outer.addLayout(footer)

    def _build_step0_check(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 4)
        lay.setSpacing(14)

        self.check_preview_card = QFrame(page)
        self.check_preview_card.setProperty("class", "card")
        pv_lay = QVBoxLayout(self.check_preview_card)
        pv_lay.setContentsMargins(0, 0, 0, 12)
        pv_lay.setSpacing(10)

        self.hdr_check_pv = CardSectionHeader(
            "Adjust Camera & Angle",
            "Position your camera so your play space is centered and clearly visible",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.check_preview_card,
        )
        self.seg_preview_mode = SegmentedControl(
            ["Depth", "RGB"],
            tooltips=["PlayStation Blue stereo depth view", "Mirrored RGB camera view"],
            font_heading=self.font_heading,
            parent=self.hdr_check_pv,
        )
        self.seg_preview_mode.indexChanged.connect(self._on_preview_mode_changed)
        self.hdr_check_pv.right_layout.addWidget(self.seg_preview_mode)
        pv_lay.addWidget(self.hdr_check_pv)

        self.lbl_check_preview = QLabel("Starting camera...", self.check_preview_card)
        self.lbl_check_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_check_preview.setMinimumSize(460, 300)
        self.lbl_check_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        pv_wrap = QHBoxLayout()
        pv_wrap.setContentsMargins(14, 0, 14, 0)
        pv_wrap.addWidget(self.lbl_check_preview)
        pv_lay.addLayout(pv_wrap, 1)

        lay.addWidget(self.check_preview_card, 3)

        self.check_side_card = QFrame(page)
        self.check_side_card.setProperty("class", "card")
        self.check_side_card.setFixedWidth(290)
        sc_lay = QVBoxLayout(self.check_side_card)
        sc_lay.setContentsMargins(0, 0, 0, 14)
        sc_lay.setSpacing(10)

        self.hdr_check_list = CardSectionHeader(
            "Camera Check",
            "Live room readiness",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.check_side_card,
        )
        sc_lay.addWidget(self.hdr_check_list)

        items_wrap = QVBoxLayout()
        items_wrap.setContentsMargins(14, 2, 14, 0)
        items_wrap.setSpacing(10)

        self.chip_lighting, self.lbl_lighting_val = self._make_status_chip("Lighting", "Checking...")
        self.chip_framing, self.lbl_framing_val = self._make_status_chip("Framing", "Step into view")
        self.chip_distance, self.lbl_distance_val = self._make_status_chip("Distance & Floor", "--")
        items_wrap.addWidget(self.chip_lighting)
        items_wrap.addWidget(self.chip_framing)
        items_wrap.addWidget(self.chip_distance)

        self.lbl_check_tip = QLabel(
            "Adjust the camera tilt until you can see yourself clearly, then continue to scan the empty room.",
            self.check_side_card,
        )
        self.lbl_check_tip.setWordWrap(True)
        items_wrap.addWidget(self.lbl_check_tip)
        items_wrap.addStretch()

        self.btn_next_clear = QPushButton("NEXT: CLEAR ROOM", self.check_side_card)
        self.btn_next_clear.setProperty("class", "btn_cta")
        self.btn_next_clear.setFixedHeight(44)
        self.btn_next_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next_clear.clicked.connect(self._go_to_clear_room_step)
        items_wrap.addWidget(self.btn_next_clear)

        sc_lay.addLayout(items_wrap, 1)
        lay.addWidget(self.check_side_card)
        return page

    def _build_step1_clear_room(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 4)
        lay.setSpacing(10)

        self.clear_room_stage = ClearRoomStage(
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=page,
        )
        lay.addWidget(self.clear_room_stage, 1)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(10)

        self.lbl_clear_help = QLabel(
            "When the room is clear for 3 seconds, a sound cue plays and the floor grid adapts automatically to your room.",
            page,
        )
        ctrl_row.addWidget(self.lbl_clear_help, 1)

        self.btn_skip_clear = QPushButton("Skip", page)
        self.btn_skip_clear.setProperty("class", "btn_secondary")
        self.btn_skip_clear.setFixedHeight(34)
        self.btn_skip_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_skip_clear.clicked.connect(self._go_to_grid_step)
        ctrl_row.addWidget(self.btn_skip_clear)

        lay.addLayout(ctrl_row)
        return page

    def _build_step2_grid(self) -> QWidget:
        page = QWidget(self.step_stack)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 6, 0, 4)
        lay.setSpacing(10)

        self.grid_stage = PlaySpaceGridStage(
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=page,
        )
        lay.addWidget(self.grid_stage, 1)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(10)

        self.lbl_grid_help = QLabel(
            "Stand in the room for 2 seconds to start the white beam, then step Left, Right, Front, and Back.",
            page,
        )
        ctrl_row.addWidget(self.lbl_grid_help, 1)

        self.btn_use_current = QPushButton("Use Current Position", page)
        self.btn_use_current.setProperty("class", "btn_secondary")
        self.btn_use_current.setFixedHeight(34)
        self.btn_use_current.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_use_current.setToolTip("Lock your current spot if a wall or furniture limits how far you can step")
        self.btn_use_current.clicked.connect(self._accept_current_square)
        ctrl_row.addWidget(self.btn_use_current)

        self.btn_restart_grid = QPushButton("Restart", page)
        self.btn_restart_grid.setProperty("class", "btn_secondary")
        self.btn_restart_grid.setFixedHeight(34)
        self.btn_restart_grid.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restart_grid.clicked.connect(self._restart_grid_step)
        ctrl_row.addWidget(self.btn_restart_grid)

        lay.addLayout(ctrl_row)
        return page

    def _build_step3_summary(self) -> QWidget:
        page = QWidget(self.step_stack)
        outer = QHBoxLayout(page)
        outer.setContentsMargins(0, 8, 0, 4)
        outer.addStretch(1)

        col_host = QWidget(page)
        col_host.setMaximumWidth(680)
        col = QVBoxLayout(col_host)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(14)

        self.summary_card = QFrame(col_host)
        self.summary_card.setProperty("class", "card")
        sc_lay = QVBoxLayout(self.summary_card)
        sc_lay.setContentsMargins(0, 0, 0, 16)
        sc_lay.setSpacing(12)

        self.hdr_summary = CardSectionHeader(
            "Play Space Ready!",
            "Here's how your room scored — save these results to keep them in Legacy PSCam",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.summary_card,
        )
        sc_lay.addWidget(self.hdr_summary)

        grid_wrap = QVBoxLayout()
        grid_wrap.setContentsMargins(16, 4, 16, 0)
        grid_wrap.setSpacing(12)

        # Room Score Hero Banner (0-100)
        self.sum_score_box = QFrame(self.summary_card)
        self.sum_score_box.setObjectName("wizardMetricChip")
        ss_lay = QVBoxLayout(self.sum_score_box)
        ss_lay.setContentsMargins(14, 12, 14, 12)
        ss_lay.setSpacing(7)

        ss_top = QHBoxLayout()
        self.lbl_sum_score_val = QLabel("-- / 100", self.sum_score_box)
        self.lbl_sum_score_rating = QLabel("Ready", self.sum_score_box)
        self.lbl_sum_score_rating.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sum_score_rating.setFixedHeight(26)
        ss_top.addWidget(self.lbl_sum_score_val)
        ss_top.addStretch()
        ss_top.addWidget(self.lbl_sum_score_rating)
        ss_lay.addLayout(ss_top)

        self.bar_sum_score = QProgressBar(self.sum_score_box)
        self.bar_sum_score.setRange(0, 100)
        self.bar_sum_score.setValue(0)
        self.bar_sum_score.setTextVisible(False)
        self.bar_sum_score.setFixedHeight(8)
        ss_lay.addWidget(self.bar_sum_score)

        self.lbl_sum_headline = QLabel("", self.sum_score_box)
        self.lbl_sum_headline.setWordWrap(True)
        ss_lay.addWidget(self.lbl_sum_headline)
        grid_wrap.addWidget(self.sum_score_box)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(10)
        self.sum_dist_chip, self.lbl_sum_dist = self._make_status_chip("Distance", "--")
        self.sum_width_chip, self.lbl_sum_width = self._make_status_chip("Play Area", "--")
        self.sum_floor_chip, self.lbl_sum_floor = self._make_status_chip("Camera Angle", "--")
        self.sum_light_chip, self.lbl_sum_light = self._make_status_chip("Lighting", "--")
        metrics_grid.addWidget(self.sum_dist_chip, 0, 0)
        metrics_grid.addWidget(self.sum_width_chip, 0, 1)
        metrics_grid.addWidget(self.sum_floor_chip, 1, 0)
        metrics_grid.addWidget(self.sum_light_chip, 1, 1)
        grid_wrap.addLayout(metrics_grid)

        self.lbl_summary_note = QLabel("", self.summary_card)
        self.lbl_summary_note.setWordWrap(True)
        grid_wrap.addWidget(self.lbl_summary_note)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_recalibrate_again = QPushButton("Recalibrate", self.summary_card)
        self.btn_recalibrate_again.setProperty("class", "btn_secondary")
        self.btn_recalibrate_again.setFixedHeight(42)
        self.btn_recalibrate_again.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_recalibrate_again.clicked.connect(self._go_to_clear_room_step)
        btn_row.addWidget(self.btn_recalibrate_again)

        self.btn_save_finish = QPushButton("SAVE TO CACHE & FINISH", self.summary_card)
        self.btn_save_finish.setProperty("class", "btn_cta")
        self.btn_save_finish.setFixedHeight(42)
        self.btn_save_finish.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_finish.clicked.connect(self._handle_save_clicked)
        btn_row.addWidget(self.btn_save_finish, 1)
        grid_wrap.addLayout(btn_row)

        sc_lay.addLayout(grid_wrap)
        col.addWidget(self.summary_card)
        col.addStretch()

        outer.addWidget(col_host, 10)
        outer.addStretch(1)
        return page

    def _make_status_chip(self, title: str, initial: str) -> Tuple[QFrame, QLabel]:
        box = QFrame(self)
        box.setObjectName("wizardMetricChip")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(2)
        lbl_t = QLabel(title.upper(), box)
        lbl_t.setObjectName("wizardChipTitle")
        lbl_v = QLabel(initial, box)
        lbl_v.setObjectName("wizardChipVal")
        lbl_v.setWordWrap(True)
        lay.addWidget(lbl_t)
        lay.addWidget(lbl_v)
        return box, lbl_v

    # -------------------------------------------------------------- lifecycle
    def start_wizard(
        self,
        *,
        cfg: Dict,
        camera_mode: str,
        camera_index: int,
        preset_str: str,
        camera_label: str,
        prewarmed_camera=None,
    ) -> None:
        self.stop_wizard()
        self._is_pscam = str(camera_mode or "webcam").strip().lower() == "pscam"
        self._room_key = f"{'pscam' if self._is_pscam else 'webcam'}:{int(camera_index)}"
        self._camera_label = camera_label or ("PlayStation 4 Camera" if self._is_pscam else f"Webcam {camera_index}")
        self._use_depth_view = self._is_pscam
        self.seg_preview_mode.setVisible(self._is_pscam)
        self.seg_preview_mode.setCurrentIndex(0 if self._use_depth_view else 1, emit=False)

        self._calibrator = PlaySpaceCalibrator(is_pscam=self._is_pscam)
        self._result = None
        self._last_snap_ts = -1.0
        self.lbl_check_preview.setPixmap(QPixmap())
        self.lbl_check_preview.setText(f"Connecting to {self._camera_label}...")
        self.lbl_footer_device.setText(f"Play Space Calibration  •  {self._camera_label}")

        self._set_step(0, animate=False)

        self._worker = _WizardCameraWorker(
            cfg=cfg,
            camera_mode=camera_mode,
            camera_index=camera_index,
            preset_str=preset_str,
            prewarmed_camera=prewarmed_camera,
        )
        self._worker.start()
        self._tick_timer.start()

    def stop_wizard(self) -> None:
        self._tick_timer.stop()
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()

    def _set_step(self, idx: int, animate: bool = True) -> None:
        self.active_step = max(0, min(3, int(idx)))
        if animate:
            self.step_stack.slide_to_index(self.active_step)
        else:
            self.step_stack.setCurrentIndex(self.active_step)
        self._style_step_pills()

    def _on_preview_mode_changed(self, idx: int) -> None:
        self._use_depth_view = (idx == 0 and self._is_pscam)

    def _go_to_clear_room_step(self) -> None:
        self._calibrator.reset_clear_room()
        self._result = None
        self._last_tick_perf = time.perf_counter()
        self._set_step(1, animate=True)

    def _go_to_grid_step(self) -> None:
        self._calibrator.adapt_grid_from_empty_room()
        self._calibrator.reset_grid()
        self._result = None
        self._last_tick_perf = time.perf_counter()
        self._set_step(2, animate=True)

    def _restart_grid_step(self) -> None:
        self._calibrator.reset_grid()
        self._result = None

    def _accept_current_square(self) -> None:
        if self.active_step != 2:
            return
        done = self._calibrator.accept_current_position()
        if done:
            play_wizard_audio_cue("done")
            self._finish_grid_step()
        else:
            play_wizard_audio_cue("square_ok")

    def _finish_grid_step(self) -> None:
        self._result = self._calibrator.finalize()
        self._populate_summary(self._result)
        self._set_step(3, animate=True)

    def _populate_summary(self, res: PlaySpaceResult) -> None:
        rep = compute_play_space_score(res)
        self.lbl_sum_score_val.setText(f"{rep.score} / 100")
        self.lbl_sum_score_rating.setText(rep.rating)
        self.bar_sum_score.setValue(rep.score)
        self.lbl_sum_headline.setText(rep.headline)
        self.lbl_sum_dist.setText(rep.distance_label)
        self.lbl_sum_width.setText(rep.space_label)
        self.lbl_sum_floor.setText(rep.camera_label)
        self.lbl_sum_light.setText(rep.lighting_label)
        self.lbl_summary_note.setText(f"Tip: {rep.tip}")

    def _handle_save_clicked(self) -> None:
        res = self._result
        rk = self._room_key
        self.stop_wizard()
        if res is not None and self._on_saved is not None:
            self._on_saved(rk, res)
        elif self._on_back is not None:
            self._on_back()

    def _handle_back_clicked(self) -> None:
        if self.active_step == 1:
            self._set_step(0, animate=True)
            return
        if self.active_step == 2:
            self._go_to_clear_room_step()
            return
        if self.active_step == 3:
            self._go_to_grid_step()
            return
        self.stop_wizard()
        if self._on_back is not None:
            self._on_back()

    # --------------------------------------------------------------- live tick
    def _on_tick(self) -> None:
        worker = self._worker
        if worker is None:
            return
        state, err_msg, snap = worker.get_snapshot()
        if state == "error":
            self.lbl_check_preview.setPixmap(QPixmap())
            self.lbl_check_preview.setText(f"Could not open {self._camera_label}:\n{err_msg}")
            self.btn_next_clear.setEnabled(False)
            return
        if snap is None:
            return

        now_wall = time.perf_counter()
        dt_wall = max(0.004, min(0.15, now_wall - self._last_tick_perf))
        self._last_tick_perf = now_wall

        is_new_frame = float(snap["ts"]) != self._last_snap_ts
        self._last_snap_ts = float(snap["ts"])

        frame = snap["frame"]
        fh, fw = frame.shape[:2]
        player = snap["player"]
        tracked = bool(snap["tracked"])
        luma = float(snap["luma"])
        stereo_z = snap["stereo_z"]
        floor_y = snap["floor_y"]
        pitch_deg = float(snap["pitch_deg"])
        depth_m = snap["depth_m"]
        empty_depth_med = snap.get("empty_depth_med")
        pj = getattr(player, "pixel_joints", None) if player is not None else None
        kj = getattr(player, "kinect_joints", None) if player is not None else None

        if self.active_step == 0:
            self.btn_next_clear.setEnabled(True)
            if is_new_frame:
                status: PlaySpaceLiveStatus = self._calibrator.observe_check_frame(
                    tracked=tracked,
                    lighting_luma=luma,
                    pixel_joints=pj,
                    kinect_joints=kj,
                    frame_w=fw,
                    frame_h=fh,
                    stereo_z_m=stereo_z,
                    floor_y_norm=floor_y,
                    pitch_deg=pitch_deg,
                )
                self._update_check_chips(status)
                pv_w = max(360, self.lbl_check_preview.width())
                pv_h = max(240, self.lbl_check_preview.height())
                s = min(pv_w / float(fw), pv_h / float(fh))
                out_w = max(160, int(round(fw * s)))
                out_h = max(120, int(round(fh * s)))
                bgr = render_wizard_preview_bgr(
                    frame,
                    depth_m=depth_m,
                    use_depth_view=(self._use_depth_view and depth_m is not None),
                    player=player,
                    floor_y_norm=status.floor_y_norm,
                    out_w=out_w,
                    out_h=out_h,
                )
                self.lbl_check_preview.setPixmap(_bgr_to_qpixmap(bgr))

        elif self.active_step == 1:
            cinfo = self._calibrator.observe_clear_room_frame(
                dt=dt_wall,
                tracked=tracked,
                empty_depth_median_m=empty_depth_med,
            )
            pip_pm = None
            if is_new_frame:
                pip_bgr = render_wizard_preview_bgr(
                    frame,
                    depth_m=depth_m,
                    use_depth_view=(self._is_pscam and depth_m is not None),
                    player=player,
                    floor_y_norm=floor_y,
                    out_w=192,
                    out_h=120,
                )
                pip_pm = _bgr_to_qpixmap(pip_bgr)

            self.clear_room_stage.set_state(
                room_clear=bool(cinfo["room_clear"]),
                countdown_int=int(cinfo["countdown_int"]),
                progress=float(cinfo["progress"]),
                hint=str(cinfo["hint"]),
                pip_pixmap=pip_pm,
            )
            if bool(cinfo["just_ticked"]) and int(cinfo["countdown_int"]) <= 3:
                play_wizard_audio_cue("tick")
            if bool(cinfo["just_completed"]):
                play_wizard_audio_cue("ready")
                self._go_to_grid_step()

        elif self.active_step == 2:
            info = self._calibrator.observe_square_frame(
                dt=dt_wall,
                tracked=tracked,
                lighting_luma=luma,
                pixel_joints=pj,
                kinect_joints=kj,
                frame_w=fw,
                frame_h=fh,
                stereo_z_m=stereo_z,
                floor_y_norm=floor_y,
                pitch_deg=pitch_deg,
            )
            pip_pm = None
            if is_new_frame:
                pip_bgr = render_wizard_preview_bgr(
                    frame,
                    depth_m=depth_m,
                    use_depth_view=(self._is_pscam and depth_m is not None),
                    player=player,
                    floor_y_norm=floor_y,
                    out_w=192,
                    out_h=120,
                )
                pip_pm = _bgr_to_qpixmap(pip_bgr)

            beam_active = bool(info["beam_active"])
            tgt = info["target"]
            grid_tag = self._calibrator.grid_label
            if not beam_active:
                title = "Step back into the play space."
                step_badge = f"STEP 3 OF 4  •  {grid_tag} GRID"
            else:
                title = "Move to the white square."
                step_badge = (
                    f"{grid_tag}  •  Position {int(info['target_index']) + 1} of {int(info['total_targets'])}  •  {tgt.title}"
                )

            self.grid_stage.set_state(
                title=title,
                hint=str(info["hint"]),
                step_badge=step_badge,
                beam_active=beam_active,
                target_col=tgt.grid_col,
                target_row=tgt.grid_row,
                player_nx=float(info["player_nx_mirror"]),
                player_z_norm=float(info["player_z_norm"]),
                tracked=bool(info["tracked"]),
                in_target=bool(info["in_target"]),
                progress=float(info["progress"]),
                pip_pixmap=pip_pm,
                grid_cols=self._calibrator.grid_cols,
                grid_rows=self._calibrator.grid_rows,
            )

            if bool(info["just_ticked"]):
                play_wizard_audio_cue("tick")
            if bool(info["completed"]):
                play_wizard_audio_cue("done")
                self._finish_grid_step()
            elif bool(info["just_advanced"]):
                play_wizard_audio_cue("ready" if info["phase"] == "squares" and int(info["target_index"]) == 0 else "square_ok")

    def _update_check_chips(self, status: PlaySpaceLiveStatus) -> None:
        if status.lighting_ok:
            self.lbl_lighting_val.setText(f"Good  (luma {status.lighting_luma:.0f})")
        else:
            self.lbl_lighting_val.setText(f"Dim  (luma {status.lighting_luma:.0f}) — add light")

        if not status.tracked:
            self.lbl_framing_val.setText("Step into view of the camera")
        elif status.head_visible and status.feet_visible:
            self.lbl_framing_val.setText("Full body visible")
        elif status.head_visible:
            self.lbl_framing_val.setText("Upper body visible (feet near edge)")
        else:
            self.lbl_framing_val.setText("Adjust camera angle to see head")

        dist_s = f"{status.distance_m:.2f} m" if status.distance_m is not None else "--"
        floor_s = f"Floor {status.floor_y_norm:.2f}" if status.floor_y_norm is not None else "Floor pending"
        self.lbl_distance_val.setText(f"{dist_s}  •  {floor_s}")

        if status.compact_hint:
            self.lbl_check_tip.setText(
                "Compact room detected — you can still calibrate and use 'Use Current Position' if needed."
            )
        else:
            self.lbl_check_tip.setText(
                "Adjust the camera tilt until you can see yourself clearly, then continue to scan the empty room."
            )

    # ------------------------------------------------------------------ theme
    def _style_step_pills(self) -> None:
        for i, pill in enumerate(self._step_pills):
            if i == self.active_step:
                pill.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 700; "
                    f"color: #FFFFFF; background-color: {PALETTE['ps_blue']}; "
                    "border: none; border-radius: 17px; padding: 0px 12px;"
                )
            elif i < self.active_step:
                pill.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
                    f"color: {PALETTE['ps_blue']}; background-color: {PALETTE['ps_blue_tint']}; "
                    f"border: 1px solid {PALETTE['ps_blue_border']}; border-radius: 17px; padding: 0px 12px;"
                )
            else:
                pill.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
                    f"color: {PALETTE['text_muted']}; background-color: transparent; "
                    f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 17px; padding: 0px 12px;"
                )

    def refresh_theme(self) -> None:
        dark = is_dark_mode()
        self.setStyleSheet(f"""
            QWidget#playSpaceWizardPage {{
                background-color: {PALETTE["bg_window"]};
            }}
            QFrame#wizardMetricChip {{
                background-color: {PALETTE["bg_card_subtle"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 10px;
            }}
            QLabel#wizardChipTitle {{
                font-family: '{self.font_heading}';
                font-size: 9.5px;
                font-weight: 700;
                letter-spacing: 0.7px;
                color: {PALETTE["text_dim"]};
                background: transparent;
                border: none;
            }}
            QLabel#wizardChipVal {{
                font-family: '{self.font_body}';
                font-size: 12px;
                font-weight: 600;
                color: {PALETTE["text_main"]};
                background: transparent;
                border: none;
            }}
        """)
        self.top_sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        self._style_step_pills()

        for hdr in (self.hdr_check_pv, self.hdr_check_list, self.hdr_summary):
            hdr.refresh_theme()
        self.seg_preview_mode.refresh_theme()

        self.lbl_check_preview.setStyleSheet(
            f"background-color: #061020; color: #BAE6FD; border-radius: 12px; "
            f"font-family: '{self.font_heading}'; font-size: 13px; border: 1px solid {PALETTE['border_subtle']};"
        )
        muted_css = (
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; "
            "background: transparent; border: none;"
        )
        self.lbl_check_tip.setStyleSheet(muted_css)
        self.lbl_clear_help.setStyleSheet(muted_css)
        self.lbl_grid_help.setStyleSheet(muted_css)
        self.lbl_summary_note.setStyleSheet(muted_css)
        if hasattr(self, "lbl_sum_score_val"):
            self.lbl_sum_score_val.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 24px; font-weight: 700; "
                f"color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
            self.lbl_sum_score_rating.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 700; "
                f"color: {PALETTE['ps_blue']}; background-color: {PALETTE['ps_blue_tint']}; "
                f"border: 1px solid {PALETTE['ps_blue_border']}; border-radius: 13px; padding: 0px 12px;"
            )
            self.lbl_sum_headline.setStyleSheet(muted_css)
            self.bar_sum_score.setStyleSheet(f"""
                QProgressBar {{
                    background-color: {'#1E293B' if dark else '#E2E8F0'};
                    border: none;
                    border-radius: 4px;
                }}
                QProgressBar::chunk {{
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 {PALETTE['ps_blue']}, stop:1 #38BDF8);
                    border-radius: 4px;
                }}
            """)
        self.lbl_footer_device.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
            f"color: {'#9BA3B4' if dark else PALETTE['text_muted']}; background: transparent;"
        )
        self.btn_back.setStyleSheet(
            f"QPushButton {{ font-family: '{self.font_heading}'; background-color: {PALETTE['bg_sidebar_btn']}; "
            f"padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )


__all__ = [
    "PlaySpaceWizardPage",
    "ClearRoomStage",
    "PlaySpaceGridStage",
    "play_wizard_audio_cue",
    "colorize_depth_ps_blue",
    "render_wizard_preview_bgr",
]
