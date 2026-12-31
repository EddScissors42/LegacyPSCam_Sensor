"""
Etapa "canto -> centro" do Skalitz Tuner, desenhada sobre a cena 3D de `tuner_scene.py`.

O boneco é um guia, não um espelho do jogador: espera no canto, mostra o caminho pondo um
pé no círculo e, quando a pessoa chega ao centro, entra por completo. Se a pessoa usar o
canto direito, a cena inteira (sala, TV e boneco) é espelhada.
"""
from __future__ import annotations

import math
import time
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QSizePolicy, QWidget

from skalitz.kinematics.tuner_flow import WalkToCenterInfo
from tools.tuner_scene import SceneActor, SceneAssets, SceneLayout, draw_actor, scene_assets

_BLUE = QColor("#7DD3FC")
_WHITE = QColor("#FFFFFF")
_GREEN = QColor("#34D399")
_BACKDROP = QColor(5, 9, 20)

_MIRROR_S = 0.45
_TEXT_S = 0.32


def _alpha(color: QColor, alpha: float) -> QColor:
    out = QColor(color)
    out.setAlpha(int(max(0.0, min(255.0, alpha))))
    return out


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class WalkToCenterStage(QWidget):
    """Sala em 3D vista de cima, com o círculo no chão e o boneco de costas para o jogador."""

    FRAME_MS = 33

    def __init__(
        self,
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        parent: Optional[QWidget] = None,
        assets: Optional[SceneAssets] = None,
    ) -> None:
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.setMinimumSize(560, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._assets = assets or scene_assets()
        self._actor = SceneActor(self._assets) if self._assets.available else None
        self._info: Optional[WalkToCenterInfo] = None
        self._pip_pixmap: Optional[QPixmap] = None
        self._progress = 0.0
        self._mirror = 0.0
        self._title = ""
        self._old_title = ""
        self._title_mix = 1.0
        self._clock = 0.0
        self._last_paint = time.perf_counter()

        self._timer = QTimer(self)
        self._timer.setInterval(self.FRAME_MS)
        self._timer.timeout.connect(self._advance)

    # -------------------------------------------------------------- estado
    def set_state(self, info: WalkToCenterInfo, pip_pixmap: Optional[QPixmap]) -> None:
        restarted = (
            info.subphase == "go_to_side" and self._info is not None and self._info.subphase != "go_to_side"
        )
        self._info = info
        if self._actor is not None:
            if restarted and not self.isVisible():
                self._actor.reset()
            self._actor.go(self.place_for(info))
        if info.title != self._title:
            self._old_title, self._title = self._title, info.title
            self._title_mix = 0.0
        if pip_pixmap is not None and not pip_pixmap.isNull():
            self._pip_pixmap = pip_pixmap
        self.update()

    @staticmethod
    def place_for(info: WalkToCenterInfo) -> str:
        """Onde o boneco deve estar: ele vai um passo à frente do jogador."""
        if info.subphase == "go_to_side":
            return "wait"
        if info.subphase == "locked" or info.foot_state == "both_in":
            return "hold"
        return "step"

    def showEvent(self, event) -> None:
        self._last_paint = time.perf_counter()
        if self._actor is not None and (self._info is None or self._info.subphase == "go_to_side"):
            self._actor.reset()
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self) -> None:
        now = time.perf_counter()
        self.step_time(min(0.1, now - self._last_paint))
        self._last_paint = now
        self.update()

    def step_time(self, dt: float) -> None:
        self._clock += dt
        if self._actor is not None:
            self._actor.advance(dt)
        info = self._info
        self._progress += (float(info.progress if info else 0.0) - self._progress) * min(1.0, dt * 14.0)
        want = 1.0 if (info is not None and info.corner_side == "right") else 0.0
        if self._mirror != want:
            delta = dt / _MIRROR_S
            self._mirror = min(want, self._mirror + delta) if want > self._mirror else max(want, self._mirror - delta)
        self._title_mix = min(1.0, self._title_mix + dt / _TEXT_S)

    # -------------------------------------------------------------- desenho
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = float(self.width()), float(self.height())
        sc = max(0.55, min(w / 1280.0, h / 720.0))
        stage = QRectF(0.0, 0.0, w, h)
        clip = QPainterPath()
        clip.addRoundedRect(stage, 16.0, 16.0)
        painter.setClipPath(clip)
        painter.fillRect(stage, _BACKDROP)

        mix = _ease(self._mirror)
        if self._actor is not None:
            if mix < 1.0:
                self._paint_scene(painter, False)
            if mix > 0.0:
                painter.setOpacity(mix)
                self._paint_scene(painter, True)
                painter.setOpacity(1.0)
        right = mix > 0.5
        self._paint_text(painter, w, h, sc, align_right=right)
        self._paint_pip(painter, w, h, sc, on_left=right)
        painter.end()

    def _paint_scene(self, painter: QPainter, mirrored: bool) -> None:
        assets, info = self._assets, self._info
        lay = assets.layout(self.width(), self.height(), mirrored)
        dpr = self.devicePixelRatioF()
        painter.drawPixmap(QPointF(0.0, 0.0), assets.room_pixmap(self.width(), self.height(), dpr, mirrored))

        going = info is None or info.subphase == "go_to_side"
        done = info is not None and (info.center_loading or info.subphase == "locked")
        one_foot = info is not None and info.foot_state in ("one_foot_left", "one_foot_right")
        pulse = 0.5 + 0.5 * math.sin(self._clock * 3.2)
        ring, corner = assets.room["ring"], assets.room["corner_ring"]
        if going:
            self._paint_ring(painter, lay, ring, _BLUE, 0.34, 0.0)
            found = info is not None and info.in_zone
            self._paint_ring(
                painter, lay, corner, _GREEN if found else _WHITE, 0.95 if found else 0.50 + 0.40 * pulse, self._progress
            )
        elif done:
            self._paint_ring(painter, lay, ring, _GREEN, 1.0, self._progress)
        else:
            self._paint_ring(painter, lay, ring, _WHITE, 1.0 if one_foot else 0.60 + 0.40 * pulse, 0.0)
        if one_foot:
            self._paint_ripple(painter, lay)
        assert self._actor is not None
        draw_actor(painter, assets, self._actor, lay)

    def _paint_ring(
        self, painter: QPainter, lay: SceneLayout, ring, color: QColor, strength: float, progress: float
    ) -> None:
        """Círculo deitado no chão, com brilho; `progress` acende o contorno aos poucos."""
        cx, cy, rx, ry = ring
        center = lay.point(cx, cy)
        rx, ry = rx * lay.scale, ry * lay.scale

        painter.save()
        painter.translate(center)
        painter.scale(1.0, ry / rx)
        glow = QRadialGradient(QPointF(0.0, 0.0), rx * 1.45)
        glow.setColorAt(0.0, _alpha(color, 30 * strength))
        glow.setColorAt(0.62, _alpha(color, 58 * strength))
        glow.setColorAt(0.70, _alpha(color, 88 * strength))
        glow.setColorAt(1.0, _alpha(color, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(0.0, 0.0), rx * 1.45, rx * 1.45)
        painter.restore()

        line = max(2.0, 7.0 * lay.scale)
        box = QRectF(center.x() - rx, center.y() - ry, rx * 2.0, ry * 2.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        loading = progress > 0.01
        painter.setPen(QPen(_alpha(_WHITE if loading else color, (70 if loading else 245) * strength), line))
        painter.drawEllipse(box)
        if loading:
            for width, alpha in ((line * 2.6, 70), (line * 1.35, 255)):
                painter.setPen(QPen(_alpha(color, alpha), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawArc(box, 90 * 16, -int(round(min(1.0, progress) * 360.0 * 16.0)))

    def _paint_ripple(self, painter: QPainter, lay: SceneLayout) -> None:
        cx, cy, rx, ry = self._assets.room["ring"]
        foot = lay.point(*self._assets.room["step_foot"])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for k in range(2):
            grow = (self._clock * 0.9 + k * 0.5) % 1.0
            size = (0.25 + 0.65 * grow) * lay.scale
            painter.setPen(QPen(_alpha(_WHITE, 190 * (1.0 - grow)), max(1.2, 3.0 * lay.scale)))
            painter.drawEllipse(foot, rx * size, ry * size)

    def _paint_text(self, painter: QPainter, w: float, h: float, sc: float, *, align_right: bool) -> None:
        """Texto grande do lado oposto ao da TV, para ler de longe."""
        info = self._info
        side = Qt.AlignmentFlag.AlignRight if align_right else Qt.AlignmentFlag.AlignLeft
        flags = side | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap
        width = w * 0.58
        left = w - 48.0 * sc - width if align_right else 48.0 * sc
        mix = _ease(self._title_mix)
        title_font = QFont(self.font_heading)
        title_font.setPixelSize(int(round(56 * sc)))
        title_font.setWeight(QFont.Weight.Light)
        painter.setFont(title_font)
        color = _GREEN if info is not None and (info.center_loading or info.subphase == "locked") else _WHITE
        box = QRectF(left, 40.0 * sc, width, 150.0 * sc)
        for text, alpha, drift in ((self._old_title, 1.0 - mix, -10.0 * mix), (self._title, mix, 14.0 * (1.0 - mix))):
            if text and alpha > 0.01:
                painter.setPen(_alpha(color, 255 * alpha))
                painter.drawText(box.translated(0.0, drift * sc), flags, text)
        if info is None or not info.hint:
            return
        used = painter.fontMetrics().boundingRect(box.toRect(), int(flags), self._title)
        hint_font = QFont(self.font_body)
        hint_font.setPixelSize(int(round(25 * sc)))
        painter.setFont(hint_font)
        painter.setPen(QColor(203, 222, 250, 225))
        painter.drawText(QRectF(left, used.bottom() + 12.0 * sc, w * 0.46 if not align_right else width, 90.0 * sc), flags, info.hint)

    def _paint_pip(self, painter: QPainter, w: float, h: float, sc: float, *, on_left: bool) -> None:
        """Imagem da câmera no canto de baixo que o boneco não usa."""
        pix = self._pip_pixmap
        if pix is None or pix.isNull():
            return
        pip_w, pip_h = 240.0 * sc, 150.0 * sc
        margin = 24.0 * sc
        rect = QRectF(margin if on_left else w - pip_w - margin, h - pip_h - margin, pip_w, pip_h)
        path = QPainterPath()
        path.addRoundedRect(rect, 12.0 * sc, 12.0 * sc)
        painter.save()
        painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
        painter.drawPixmap(rect, pix, QRectF(pix.rect()))
        info = self._info
        if info is not None and info.distance_m is not None:
            label = f"{info.distance_m:.1f} m".replace(".", ",")
            font = QFont(self.font_body)
            font.setPixelSize(int(round(15 * sc)))
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            tag_w = painter.fontMetrics().horizontalAdvance(label) + 18.0 * sc
            tag = QRectF(rect.left() + 8.0 * sc, rect.bottom() - 34.0 * sc, tag_w, 26.0 * sc)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(4, 12, 28, 190))
            painter.drawRoundedRect(tag, 13.0 * sc, 13.0 * sc)
            painter.setPen(_WHITE)
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()
        painter.setPen(QPen(QColor(255, 255, 255, 110), 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
