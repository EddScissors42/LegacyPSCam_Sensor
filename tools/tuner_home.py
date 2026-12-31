"""
Opening screens of the Skalitz Tuner (`tools/skalitz_tuner.py`): everything the person sees before and
around the calibration stages.

  - HomePage:           two large cards in the look of the sidebar buttons (`DeviceNavCard`).
  - TutorialPage:       full-screen texts, one idea per screen, that move on by themselves or by hand.
  - CameraTroublePage:  the same look, saying in plain words that the camera is missing, with a retry.
  - StepProgress:       thin progress line shown above the calibration stages.
  - FadeStack:          QStackedWidget with an eased cross-fade between live pages.

These widgets know nothing about the camera or the calibrator. The window tells the tutorial whether the
camera is "starting", "ready" or in "trouble", and the tutorial never finishes before it is ready.
"""
from __future__ import annotations

import math
import time
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QElapsedTimer,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap, QRegion
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QPushButton, QStackedWidget, QWidget

from ui.icons import generate_icons_pil
from ui.theme import PALETTE
from ui.widgets import pil_to_qpixmap

FRAME_MS = 16           # while something moves on the screen
IDLE_FRAME_MS = 40      # only the slow background moves
SURFACE_FADE_MS = 480
STAGE_FADE_MS = 420

KEYBOARD_FOCUS_REASONS = (
    Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason,
    Qt.FocusReason.ShortcutFocusReason,
)


# =============================================================================
# TEXTS
# =============================================================================
class Screen(NamedTuple):
    title: str
    body: str


TUTORIAL_SCREENS: Tuple[Screen, ...] = (
    Screen("Olá!", "Vamos preparar o seu espaço para dançar."),
    Screen("Deixe o chão livre", "Afaste o que estiver no caminho e fique onde a câmera veja você dos pés à cabeça."),
    Screen("É só seguir o boneco", "Vá até o canto, entre no círculo e depois ande por todo o seu espaço."),
    Screen("Tudo pronto", "Fique de pé na frente da câmera. Já vamos começar."),
)
WAITING_SCREEN = Screen("Só um instante", "Estamos ligando a câmera.")

CAMERA_TROUBLES = {
    "missing": Screen(
        "Não achamos a câmera",
        "Confira se a PlayStation 4 Camera está bem encaixada na entrada USB do computador e tente de novo.",
    ),
    "busy": Screen(
        "A câmera está ocupada",
        "Feche outros programas que usam a câmera e tente de novo. "
        "Se continuar, confira a câmera no Legacy PSCam Sensor.",
    ),
    "silent": Screen(
        "A câmera não respondeu",
        "Tire o cabo da câmera, encaixe de novo e tente outra vez.",
    ),
    "lost": Screen(
        "Perdemos a câmera",
        "A imagem parou de chegar. Confira o cabo da câmera e tente de novo.",
    ),
}


def camera_trouble_kind(error_message: str) -> str:
    """Which plain-words explanation fits an error raised while opening the PlayStation 4 Camera."""
    low = str(error_message or "").lower()
    if "não detectada" in low or "not detected" in low:
        return "missing"
    if "indisponível" in low or "outro aplicativo" in low or "busy" in low or "access" in low:
        return "busy"
    return "silent"


# `compute_play_space_score` is shared with the English app: these are all the sentences it can return.
_REPORT_PT = {
    "Excellent": "Excelente",
    "Needs Adjustment": "Precisa de ajuste",
    "Good": "Bom",
    "Fair": "Razoável",
    "Your play space is set up great for full-body dancing.": "Seu espaço está ótimo para dançar com o corpo todo.",
    "Ready to dance with solid, reliable tracking.": "Tudo certo para dançar.",
    "Playable space — a small tweak or two will make it even better.":
        "Dá para dançar. Um ou dois ajustes deixam ainda melhor.",
    "You're too close to the camera (or sitting down) — step back so it sees your whole body.":
        "Você está muito perto da câmera. Dê uns passos para trás até ela ver o seu corpo todo.",
    "Your camera has a tough view — try adjusting light or distance.":
        "A câmera não está vendo bem. Tente melhorar a luz ou a distância.",
    "Stand up and step back at least 1.5 m from the camera.":
        "Fique de pé a pelo menos 1,5 m da câmera.",
    "Turn on a room light so the camera sees your arms clearly.":
        "Acenda uma luz para a câmera ver bem os seus braços.",
    "Enable Small Space Assist in Tracking for smoother moves in tighter rooms.":
        "Deixe ligado o ajuste para espaços pequenos.",
    "Aim the camera a little straighter toward your chest.":
        "Aponte a câmera um pouco mais para o seu peito.",
    "Everything looks well balanced — you're ready to dance!": "Está tudo certo. Agora é só dançar!",
}

ROOM_FOR = {
    "2p_duo": "Cabem duas pessoas dançando",
    "1p_comfortable": "Bom para uma pessoa",
    "1p_compact": "Espaço pequeno, para uma pessoa",
}


def report_in_portuguese(text: str) -> str:
    """Rating, headline or tip of the space score in Portuguese; an unknown sentence is returned as it came."""
    exact = _REPORT_PT.get(text)
    if exact is not None:
        return exact
    for english, portuguese in _REPORT_PT.items():
        if len(english) > 20:
            text = text.replace(english, portuguese)
    return text


def reading_time_ms(screen: Screen) -> int:
    """Time a screen stays up: a calm start plus about three and a half words a second."""
    words = len(f"{screen.title} {screen.body}".split())
    return 1800 + 280 * words


# =============================================================================
# DRAWING HELPERS
# =============================================================================
def ui_scale(w: float, h: float) -> float:
    return max(0.72, min(2.4, min(w / 1280.0, h / 720.0)))


def _ease(t: float, curve: QEasingCurve.Type = QEasingCurve.Type.OutCubic) -> float:
    return QEasingCurve(curve).valueForProgress(max(0.0, min(1.0, t)))


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor.fromRgbF(*(x + (y - x) * t for x, y in zip(a.getRgbF(), b.getRgbF(), strict=True)))


def _font(family: str, px: float, weight: QFont.Weight, *, tracking_pct: float = 100.0) -> QFont:
    font = QFont(family)
    font.setPixelSize(max(8, int(round(px))))
    font.setWeight(weight)
    if tracking_pct != 100.0:
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, tracking_pct)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


class TunerBackdrop:
    """
    Slow, dark, blue background shared by the opening pages, so a fade between two of them only moves the text.

    The glows are drawn once as dithered pictures (a plain 8-bit gradient this dark shows bands) and then only
    moved around, which costs a few milliseconds a frame even in full screen.
    """

    _GLOWS = (
        # color, strength, size (of the height), center, travel, seconds per turn
        ((26, 115, 232), 0.40, 1.55, (0.34, 1.00), (0.14, 0.07), 64.0),
        ((56, 82, 214), 0.25, 1.30, (0.84, 0.16), (0.11, 0.12), 83.0),
    )

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._key: Optional[Tuple[int, int]] = None
        self._base = QPixmap()
        self._glow_pix: List[QPixmap] = []
        self._dots = np.random.default_rng(7)

    def _build(self, w: int, h: int) -> None:
        """Size in device pixels."""
        ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        noise = self._dots.random((h, w), dtype=np.float32)
        base = np.empty((h, w, 4), dtype=np.uint8)
        for i, (top, bottom) in enumerate(((30.0, 19.0), (20.0, 12.0), (14.0, 9.0))):  # B, G, R
            base[..., i] = (top + (bottom - top) * ramp + noise).astype(np.uint8)
        base[..., 3] = 255
        self._base = self._to_pixmap(base, QImage.Format.Format_RGB32)

        self._glow_pix = []
        for (r, g, b), strength, size, *_ in self._GLOWS:
            n = int(min(1700, max(64, size * h)))
            axis = np.linspace(-1.0, 1.0, n, dtype=np.float32) ** 2
            alpha = np.clip(1.0 - (axis[None, :] + axis[:, None]), 0.0, 1.0) ** 2 * (255.0 * strength)
            noise = self._dots.random((n, n), dtype=np.float32) * (alpha > 0.0)
            glow = np.empty((n, n, 4), dtype=np.uint8)
            for i, c in enumerate((b, g, r, 255)):  # premultiplied; the same noise keeps color <= alpha
                glow[..., i] = (alpha * (c / 255.0) + noise).astype(np.uint8)
            self._glow_pix.append(self._to_pixmap(glow, QImage.Format.Format_ARGB32_Premultiplied))

    @staticmethod
    def _to_pixmap(pixels: np.ndarray, fmt: QImage.Format) -> QPixmap:
        h, w = pixels.shape[:2]
        return QPixmap.fromImage(QImage(pixels.data, w, h, 4 * w, fmt).copy())

    def paint(self, painter: QPainter, w: int, h: int, dpr: float) -> None:
        key = (max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        if key != self._key:
            self._key = key
            self._build(*key)
        target = QRectF(0.0, 0.0, w, h)
        painter.drawPixmap(target, self._base, QRectF(self._base.rect()))
        t = time.perf_counter() - self._t0
        for pix, (_c, _s, size, (cx, cy), (dx, dy), period) in zip(self._glow_pix, self._GLOWS, strict=True):
            turn = 2.0 * math.pi * t / period
            side = round(size * h * dpr) / dpr
            x = round(((cx + dx * math.sin(turn)) * w - side * 0.5) * dpr) / dpr
            y = round(((cy + dy * math.cos(turn * 0.8)) * h - side * 0.5) * dpr) / dpr
            painter.drawPixmap(QRectF(x, y, side, side), pix, QRectF(pix.rect()))


def _balanced_box(font: QFont, text: str, max_w: float, flags: int) -> QRectF:
    """Text area narrowed until just before one more line is needed, so no line is left with a single word."""
    metrics = QFontMetricsF(font)
    best = metrics.boundingRect(QRectF(0, 0, max_w, 1e5), flags, text)
    if best.height() < metrics.height() * 1.5:
        return QRectF(0, 0, max_w, best.height())
    low, high = max_w * 0.4, max_w
    for _ in range(8):
        middle = (low + high) * 0.5
        if metrics.boundingRect(QRectF(0, 0, middle, 1e5), flags, text).height() > best.height() + 1.0:
            low = middle
        else:
            high = middle
    return QRectF(0, 0, math.ceil(high) + 2, best.height())


def _paint_message(
    painter: QPainter, screen: Screen, w: float, h: float, *, big_family: str, body_family: str, center: float = 0.46
) -> float:
    """Draws the very large title and the line under it, centered. Returns the bottom of the text."""
    sc = ui_scale(w, h)
    wrap = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap

    title_font = _font(big_family, 76 * sc, QFont.Weight.Light, tracking_pct=98.5)
    body_font = _font(body_family, 23 * sc, QFont.Weight.Normal)
    title_box = _balanced_box(title_font, screen.title, w * 0.86, wrap)
    body_box = _balanced_box(body_font, screen.body, min(w * 0.82, 760 * sc), wrap)

    gap = 20 * sc
    top = h * center - (title_box.height() + gap + body_box.height()) * 0.5
    painter.setPen(QColor("#FFFFFF"))
    painter.setFont(title_font)
    painter.drawText(title_box.translated((w - title_box.width()) * 0.5, top).adjusted(0, 0, 0, 4), wrap, screen.title)
    top += title_box.height() + gap
    painter.setPen(QColor(198, 212, 235))
    painter.setFont(body_font)
    painter.drawText(body_box.translated((w - body_box.width()) * 0.5, top).adjusted(0, 0, 0, 4), wrap, screen.body)
    return top + body_box.height()


def _ghost_button(text: str, parent: QWidget, family: str) -> QPushButton:
    """Discreet text button for the opening pages."""
    btn = QPushButton(text, parent)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    btn.setStyleSheet(
        f"QPushButton {{ font-family: '{family}'; font-size: 14px; font-weight: 500; color: rgba(214, 226, 245, 0.62);"
        " background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 7px 14px; }"
        "QPushButton:hover { color: #FFFFFF; background: rgba(148, 190, 255, 0.12); }"
        "QPushButton:focus { color: #FFFFFF; border-color: rgba(255, 255, 255, 0.85); }"
    )
    btn.adjustSize()
    return btn


class _LivePage(QWidget):
    """Opening page: shared background plus a repaint timer that runs only while the page is on the screen."""

    def __init__(self, backdrop: TunerBackdrop, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._backdrop = backdrop
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._frame_timer = QTimer(self)
        self._frame_timer.setInterval(IDLE_FRAME_MS)
        self._frame_timer.timeout.connect(self._on_frame)

    def _moving(self) -> bool:
        return False

    def _on_frame(self) -> None:
        wanted = FRAME_MS if self._moving() else IDLE_FRAME_MS
        if self._frame_timer.interval() != wanted:
            self._frame_timer.setInterval(wanted)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._frame_timer.start(FRAME_MS)

    def hideEvent(self, event) -> None:
        self._frame_timer.stop()
        super().hideEvent(event)

    def handle_key(self, _key: int) -> bool:
        return False


# =============================================================================
# FADING STACK
# =============================================================================
class _FadeCover(QWidget):
    """Sits over the stack during a fade and draws both pages itself, so neither page repaints underneath."""

    def __init__(self, stack: "FadeStack") -> None:
        super().__init__(stack)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.old = QPixmap()
        self.new = QPixmap()
        self.progress = 0.0
        self.hide()

    def paintEvent(self, _event) -> None:
        stack: FadeStack = self.parentWidget()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        t = self.progress
        if stack.opaque_pages:
            painter.drawPixmap(0, 0, self.new)
            painter.setOpacity(1.0 - _ease(t, QEasingCurve.Type.InOutSine))
            painter.drawPixmap(0, 0, self.old)
        else:
            painter.fillRect(self.rect(), QColor(PALETTE["bg_window"]))
            # The old page is mostly gone before the new one is readable: two texts barely cross
            painter.setOpacity(1.0 - _ease(t / 0.68, QEasingCurve.Type.InOutSine))
            painter.drawPixmap(QPointF(0.0, -0.6 * stack.drift * _ease(t)), self.old)
            painter.setOpacity(_ease((t - 0.22) / 0.78, QEasingCurve.Type.InOutSine))
            painter.drawPixmap(QPointF(0.0, stack.drift * (1.0 - _ease(t))), self.new)
        painter.end()


class FadeStack(QStackedWidget):
    """
    QStackedWidget that cross-fades. The page index changes at once and the new page keeps living under the
    fade: its picture is taken again while it appears, so an animated stage does not jump when the fade ends.

    `opaque_pages`: every page paints its whole area (the old one just dissolves into the new one). Otherwise
    both fade over the window color and the new page drifts up by `drift` pixels.
    """

    def __init__(self, parent: Optional[QWidget] = None, *, opaque_pages: bool = False, drift: float = 18.0) -> None:
        super().__init__(parent)
        self.opaque_pages = bool(opaque_pages)
        self.drift = float(drift)
        self._cover = _FadeCover(self)
        self._refreshed = QElapsedTimer()
        self._refresh_ms = 30.0
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.valueChanged.connect(self._on_progress)
        self._anim.finished.connect(self._end)

    def is_fading(self) -> bool:
        return self._cover.isVisible()

    def fade_to(self, index: int, duration: int = STAGE_FADE_MS) -> None:
        if index == self.currentIndex() or not (0 <= index < self.count()):
            return
        if not self.isVisible() or self.width() <= 0 or self.height() <= 0:
            self.setCurrentIndex(index)
            return
        # A fade that is still running continues from what is on the screen now
        old = self._cover.grab() if self.is_fading() else self._picture(self.currentWidget())
        self._anim.stop()
        self.setCurrentIndex(index)
        cover = self._cover
        cover.old, cover.progress = old, 0.0
        cover.setGeometry(self.rect())
        self._take_new()
        cover.show()
        cover.raise_()
        self._anim.setDuration(max(1, int(duration)))
        self._anim.start()

    def _picture(self, page: QWidget) -> QPixmap:
        if self.opaque_pages:
            return page.grab()
        dpr = page.devicePixelRatioF()
        pix = QPixmap(page.size() * dpr)
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)  # `grab` would put a plain window color behind the page
        page.render(pix, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
        return pix

    def _take_new(self) -> None:
        started = time.perf_counter()
        self._cover.new = self._picture(self.currentWidget())
        # A page that is slow to draw is photographed less often, so the fade itself stays smooth
        self._refresh_ms = max(30.0, min(150.0, 6000.0 * (time.perf_counter() - started)))
        self._refreshed.start()

    def _on_progress(self, value) -> None:
        if not self._cover.isVisible():
            return
        self._cover.progress = float(value)
        if self._refreshed.elapsed() >= self._refresh_ms:
            self._take_new()
        self._cover.update()

    def _end(self) -> None:
        self._cover.hide()
        self._cover.old = self._cover.new = QPixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.is_fading():
            self._anim.stop()
            self._end()


# =============================================================================
# HOME
# =============================================================================
def _paint_space_icon(painter: QPainter, box: QRectF, color: QColor) -> None:
    """A person standing in a circle on the floor, in the flat style of the sidebar icons."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    u = box.height() / 26.0
    cx = box.center().x()

    def ring(half_w: float, half_h: float, y: float, line: float) -> None:
        painter.setPen(QPen(color, line * u, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Open at the back, where the person stands in front of the line
        rect = QRectF(cx - half_w * u, box.top() + (y - half_h) * u, 2 * half_w * u, 2 * half_h * u)
        painter.drawArc(rect, 132 * 16, 276 * 16)

    ring(16.5, 5.6, 19.4, 1.9)
    ring(9.6, 2.9, 19.4, 1.7)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, box.top() + 3.7 * u), 3.2 * u, 3.2 * u)
    body = QPainterPath()
    body.addRoundedRect(QRectF(cx - 4.0 * u, box.top() + 8.0 * u, 8.0 * u, 11.6 * u), 3.6 * u, 3.6 * u)
    painter.drawPath(body)
    painter.restore()


class HomeCard(QAbstractButton):
    """
    Large version of the sidebar button (`DeviceNavCard`): icon on the left, title and one line of text.
    The current card is filled with PlayStation blue, as the open page is in the sidebar.
    """

    hovered = Signal()

    def __init__(self, title: str, subtitle: str, *, font_heading: str, font_body: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setText(title)
        self.subtitle = subtitle
        self._font_heading = font_heading
        self._font_body = font_body
        self._icons: Optional[Tuple[QPixmap, QPixmap]] = None
        self._current = False
        self._glow = 0.0
        self._ring = False
        self.appear = 1.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(title)
        self.setAccessibleDescription(subtitle)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(190)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_glow)

    def set_icons(self, active: QPixmap, inactive: QPixmap) -> None:
        self._icons = (active, inactive)
        self.update()

    def is_current(self) -> bool:
        return self._current

    def set_current(self, current: bool) -> None:
        if current == self._current:
            return
        self._current = bool(current)
        self._anim.stop()
        self._anim.setStartValue(self._glow)
        self._anim.setEndValue(1.0 if current else 0.0)
        self._anim.start()

    def has_focus_ring(self) -> bool:
        return self._ring

    def _on_glow(self, value) -> None:
        self._glow = float(value)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(620, 116)

    def enterEvent(self, event) -> None:
        self.hovered.emit()
        super().enterEvent(event)

    def focusInEvent(self, event) -> None:
        self._ring = event.reason() in KEYBOARD_FOCUS_REASONS
        if self._ring:
            self.hovered.emit()
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:
        self._ring = False
        super().focusOutEvent(event)
        self.update()

    def keyPressEvent(self, event) -> None:
        # Arrows, Enter and Space are handled in one place, by the window
        event.ignore()

    def paintEvent(self, _event) -> None:
        if self.appear <= 0.0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setOpacity(self.appear)
        h = float(self.height())
        box = QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        radius = box.height() * 11.0 / 58.0
        u = h / 58.0  # the sidebar button is 58 px high

        blue = QColor(PALETTE["ps_blue_active"] if self.isDown() else PALETTE["ps_blue"])
        idle = QColor(PALETTE["bg_card"])
        idle.setAlphaF(0.72)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_mix(idle, blue, self._glow))
        painter.drawRoundedRect(box, radius, radius)
        if self._glow < 1.0:
            line = QColor(148, 176, 224, int(round(38 * (1.0 - self._glow))))
            painter.setPen(QPen(line, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

        icon = QRectF(13.0 * u, (h - 26.0 * u) * 0.5, 38.0 * u, 26.0 * u)
        if self._icons is not None:
            for pix, amount in ((self._icons[1], 1.0 - self._glow), (self._icons[0], self._glow)):
                if amount > 0.0 and not pix.isNull():
                    painter.setOpacity(self.appear * amount)
                    painter.drawPixmap(icon, pix, QRectF(pix.rect()))
            painter.setOpacity(self.appear)
        else:
            _paint_space_icon(painter, icon, _mix(QColor(124, 179, 255), QColor("#FFFFFF"), self._glow))

        left = icon.right() + 12.0 * u
        text_w = self.width() - left - 30.0 * u
        title_font = _font(self._font_heading, 12.4 * u, QFont.Weight.DemiBold)
        body_font = _font(self._font_body, 7.9 * u, QFont.Weight.Normal)
        title_h, body_h = QFontMetricsF(title_font).height(), QFontMetricsF(body_font).height()
        top = (h - title_h - 1.5 * u - body_h) * 0.5
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.setPen(_mix(QColor(PALETTE["text_main"]), QColor("#FFFFFF"), self._glow))
        painter.setFont(title_font)
        painter.drawText(QRectF(left, top, text_w, title_h), flags, self.text())
        painter.setPen(_mix(QColor(PALETTE["text_muted"]), QColor(PALETTE["text_nav_sub_active"]), self._glow))
        painter.setFont(body_font)
        painter.drawText(QRectF(left, top + title_h + 1.5 * u, text_w, body_h), flags, self.subtitle)

        chevron = QColor(255, 255, 255, int(round(70 + 185 * self._glow)))
        painter.setPen(QPen(chevron, 1.15 * u, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        cx, cy = self.width() - (17.0 - 1.5 * self._glow) * u, h * 0.5
        painter.drawPolyline([QPointF(cx - 2.2 * u, cy - 4.0 * u), QPointF(cx + 1.8 * u, cy), QPointF(cx - 2.2 * u, cy + 4.0 * u)])

        if self._ring:
            painter.setPen(QPen(QColor("#FFFFFF"), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), radius + 1.0, radius + 1.0)
        painter.end()


class HomePage(_LivePage):
    """First page of the app: its name, one line and the two things it does."""

    space_requested = Signal()
    camera_requested = Signal()
    fullscreen_requested = Signal()
    exit_requested = Signal()

    TITLE = "Skalitz Tuner"
    LINE = "Deixe a sua sala e a sua câmera prontas para dançar."

    def __init__(
        self, backdrop: TunerBackdrop, *, font_title: str, font_heading: str, font_body: str, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(backdrop, parent)
        self._font_title = font_title
        self._font_body = font_body
        self._intro = QElapsedTimer()
        self._intro.start()
        self._painted = False

        fonts = {"font_heading": font_heading, "font_body": font_body, "parent": self}
        self.card_space = HomeCard(
            "Calibração de Espaço", "Ande pela sala e a câmera aprende onde você dança.", **fonts
        )
        self.card_camera = HomeCard("Verificar Câmera", "Veja a imagem, a luz e a distância antes de dançar.", **fonts)
        ps_active, ps_idle, *_ = generate_icons_pil(target_box=(76, 52), scale=4, dark_mode=True)
        self.card_camera.set_icons(pil_to_qpixmap(ps_active, dpr=1.0), pil_to_qpixmap(ps_idle, dpr=1.0))
        self.cards: Tuple[HomeCard, ...] = (self.card_space, self.card_camera)
        for card in self.cards:
            card.hovered.connect(lambda c=card: self._select(c))
        self.card_space.clicked.connect(self.space_requested)
        self.card_camera.clicked.connect(self.camera_requested)
        self._select(self.card_space)

        self.btn_fullscreen = _ghost_button("Tela cheia", self, font_heading)
        self.btn_fullscreen.setToolTip("Tela cheia ou janela (F11)")
        self.btn_fullscreen.clicked.connect(self.fullscreen_requested)
        self.btn_exit = _ghost_button("Sair", self, font_heading)
        self.btn_exit.clicked.connect(self.exit_requested)

    INTRO_MS = 1100

    def set_fullscreen(self, fullscreen: bool) -> None:
        self.btn_fullscreen.setText("Janela" if fullscreen else "Tela cheia")
        self.btn_fullscreen.adjustSize()
        self._place()

    def play_intro(self) -> None:
        self._intro.restart()
        self._select(self.card_space)
        self._place()

    def _moving(self) -> bool:
        return self._intro.elapsed() < self.INTRO_MS + 60

    def _part(self, start: float, length: float = 0.55) -> float:
        """Progress of one piece of the entrance: the pieces rise one after the other."""
        return _ease((self._intro.elapsed() / self.INTRO_MS - start) / length)

    def _select(self, card: HomeCard) -> None:
        for other in self.cards:
            other.set_current(other is card)

    def current_card(self) -> HomeCard:
        return next(card for card in self.cards if card.is_current())

    def handle_key(self, key: int) -> bool:
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Left):
            step = 1 if key in (Qt.Key.Key_Down, Qt.Key.Key_Right) else -1
            index = max(0, min(len(self.cards) - 1, self.cards.index(self.current_card()) + step))
            self._select(self.cards[index])
            self.cards[index].setFocus(Qt.FocusReason.TabFocusReason)
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.current_card().click()
            return True
        return False

    def _on_frame(self) -> None:
        self._place()
        super()._on_frame()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        w, h = self.width(), self.height()
        sc = ui_scale(w, h)
        card_w, card_h = int(round(620 * sc)), int(round(116 * sc))
        top = h * 0.44
        for i, card in enumerate(self.cards):
            card.appear = self._part(0.18 + 0.14 * i)
            y = top + i * (card_h + 16 * sc) + 26 * sc * (1.0 - card.appear)
            card.setGeometry(QRect(int((w - card_w) / 2), int(round(y)), card_w, card_h))
        x = w - 20
        for btn in (self.btn_exit, self.btn_fullscreen):
            x -= btn.width()
            btn.move(x, 16)
            x -= 4

    def paintEvent(self, _event) -> None:
        w, h = self.width(), self.height()
        sc = ui_scale(w, h)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._backdrop.paint(painter, w, h, self.devicePixelRatioF())
        if not self._painted:  # the entrance starts when there is a screen to see it on
            self._painted = True
            self._intro.restart()
        shown = self._part(0.0)
        painter.setOpacity(shown)
        rise = 22 * sc * (1.0 - shown)
        center = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(_font(self._font_title, 54 * sc, QFont.Weight.DemiBold))
        painter.drawText(QRectF(0, h * 0.215 + rise, w, 74 * sc), center, self.TITLE)
        painter.setPen(QColor(182, 199, 226))
        painter.setFont(_font(self._font_body, 19 * sc, QFont.Weight.Normal))
        painter.drawText(QRectF(0, h * 0.215 + 78 * sc + rise, w, 30 * sc), center, self.LINE)
        painter.end()


# =============================================================================
# TUTORIAL
# =============================================================================
class TutorialPage(_LivePage):
    """
    One idea per screen in very large light text. Screens change by themselves after enough reading time, or
    with a click, Space, Enter or the arrows. When the camera is not ready at the end, it waits on the
    "Só um instante" screen; when the camera failed, it hands over (`troubled`) instead of moving on.
    """

    finished = Signal()
    troubled = Signal()
    left = Signal()

    FADE_MS = 760
    WAITING = -1
    MIN_WAIT_MS = 900

    def __init__(
        self,
        backdrop: TunerBackdrop,
        *,
        font_heading: str,
        font_body: str,
        screens: Sequence[Screen] = TUTORIAL_SCREENS,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(backdrop, parent)
        self._font_big = font_heading
        self._font_body = font_body
        self.screens: Tuple[Screen, ...] = tuple(screens)
        self.index = 0
        self._resume_at = len(self.screens)
        self._camera = "starting"
        self._over = True

        self._old: Optional[QPixmap] = None
        self._old_opacity = 1.0
        self._new: Optional[QPixmap] = None
        self._new_key: Optional[tuple] = None
        self._fade = QElapsedTimer()
        self._fade.start()

        self._hold = QTimer(self)
        self._hold.setSingleShot(True)
        self._hold.timeout.connect(self.advance)

        self.btn_skip = _ghost_button("Pular", self, font_heading)
        self.btn_skip.setToolTip("Ir direto para a calibração")
        self.btn_skip.clicked.connect(self.skip)

    # ------------------------------------------------------------------ flow
    def start(self) -> None:
        self._camera = "starting"
        self._over = False
        self._new = self._old = None
        self._resume_at = len(self.screens)
        self._show(0)

    def set_camera(self, state: str) -> None:
        """`state`: "starting", "ready" or "trouble". Called all the time by the window."""
        self._camera = state
        if self._over or self.index != self.WAITING:
            return
        if state == "trouble" or (state == "ready" and self._fade.elapsed() >= self.MIN_WAIT_MS):
            self._go(self._resume_at)

    def wait_for_camera(self, *, then_start: bool = False) -> None:
        """Back from the camera-trouble page: waits, then continues where it stopped (or goes to the stage)."""
        self._camera = "starting"
        self._over = False
        if then_start:
            self._resume_at = len(self.screens)
        self._new = self._old = None
        self._show(self.WAITING)

    def advance(self) -> None:
        if not self._over and self.index != self.WAITING:
            self._go(self.index + 1)

    def back(self) -> None:
        if self._over:
            return
        if self.index in (0, self.WAITING):
            self.stop()
            self.left.emit()
        else:
            self._go(self.index - 1)

    def skip(self) -> None:
        if not self._over and self.index != self.WAITING:
            self._go(len(self.screens))

    def stop(self) -> None:
        self._over = True
        self._hold.stop()

    def _go(self, index: int) -> None:
        if self._camera == "trouble":
            self._resume_at = index
            self.stop()
            self.troubled.emit()
        elif index < len(self.screens):
            self._show(index)
        elif self._camera == "ready":
            self.stop()
            self.finished.emit()
        else:
            self._resume_at = index
            self._show(self.WAITING)

    def _show(self, index: int) -> None:
        self._old_opacity = self._new_opacity()
        self._old = self._new
        self._new = None
        self.index = index
        self._fade.restart()
        self._hold.stop()
        screen = self.current_screen()
        self.setAccessibleName(f"{screen.title}. {screen.body}")
        self.btn_skip.setVisible(index != self.WAITING)
        if index != self.WAITING:
            self._hold.start(reading_time_ms(screen))
        self._frame_timer.setInterval(FRAME_MS)
        self.update()

    def current_screen(self) -> Screen:
        return WAITING_SCREEN if self.index == self.WAITING else self.screens[self.index]

    # ---------------------------------------------------------------- input
    def handle_key(self, key: int) -> bool:
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.advance()
        elif key == Qt.Key.Key_Left:
            self.back()
        else:
            return False
        return True

    def mousePressEvent(self, event) -> None:
        # The second click of a double click on the card lands here: it must not skip the greeting
        just_opened = self.index == 0 and self._fade.elapsed() < SURFACE_FADE_MS
        if event.button() == Qt.MouseButton.LeftButton and not just_opened:
            self.advance()
        event.accept()

    # ------------------------------------------------------------- painting
    def _moving(self) -> bool:
        return self._fade.elapsed() < self.FADE_MS + 60 or self.index == self.WAITING

    def _new_opacity(self) -> float:
        # The next text starts to appear when the last one is mostly gone
        return _ease((self._fade.elapsed() / self.FADE_MS - 0.32) / 0.68, QEasingCurve.Type.InOutSine)

    def _text_picture(self) -> QPixmap:
        """The whole text as one picture: it can then move by fractions of a pixel, without shaking."""
        dpr = self.devicePixelRatioF()
        key = (self.index, self.width(), self.height(), dpr)
        if self._new is None or key != self._new_key:
            pix = QPixmap(max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
            pix.setDevicePixelRatio(dpr)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            _paint_message(
                painter, self.current_screen(), self.width(), self.height(),
                big_family=self._font_big, body_family=self._font_body,
            )
            painter.end()
            if self._new_key is not None and self._new_key[1:] != key[1:]:
                self._old = None  # the last text was drawn for another window size
            self._new, self._new_key = pix, key
        return self._new

    def paintEvent(self, _event) -> None:
        w, h = self.width(), self.height()
        sc = ui_scale(w, h)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._backdrop.paint(painter, w, h, self.devicePixelRatioF())

        t = self._fade.elapsed() / self.FADE_MS
        new = self._text_picture()
        if self._old is not None and t < 0.55:
            gone = _ease(t / 0.55, QEasingCurve.Type.InOutSine)
            painter.setOpacity(self._old_opacity * (1.0 - gone))
            painter.drawPixmap(QPointF(0.0, -20 * sc * gone), self._old)
        shown = self._new_opacity()
        if shown > 0.0:
            painter.setOpacity(shown)
            rise = 30 * sc * (1.0 - _ease((t - 0.32) / 0.68))
            painter.drawPixmap(QPointF(0.0, rise), new)
        painter.setOpacity(1.0)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.index == self.WAITING:
            self._paint_waiting_dots(painter, w * 0.5, h * 0.66, sc)
        else:
            self._paint_position(painter, w * 0.5, h - 40 * sc, sc)
        painter.end()

    def _paint_position(self, painter: QPainter, cx: float, y: float, sc: float) -> None:
        dot, wide, gap = 5.0 * sc, 20.0 * sc, 9.0 * sc
        x = cx - ((len(self.screens) - 1) * (dot + gap) + wide) * 0.5
        for i in range(len(self.screens)):
            length = wide if i == self.index else dot
            painter.setBrush(QColor(214, 230, 255, 190 if i == self.index else 62))
            painter.drawRoundedRect(QRectF(x, y, length, dot), dot * 0.5, dot * 0.5)
            x += length + gap

    def _paint_waiting_dots(self, painter: QPainter, cx: float, y: float, sc: float) -> None:
        t = time.perf_counter()
        shown = min(1.0, self._fade.elapsed() / 900.0)
        for i in range(5):
            beat = 0.5 + 0.5 * math.sin(t * 3.4 - i * 0.7)
            r = (3.0 + 1.6 * beat) * sc
            painter.setBrush(QColor(125, 190, 255, int(shown * (50 + 180 * beat))))
            painter.drawEllipse(QPointF(cx + (i - 2) * 19 * sc, y), r, r)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.btn_skip.move(self.width() - self.btn_skip.width() - 26, self.height() - self.btn_skip.height() - 22)


# =============================================================================
# CAMERA TROUBLE
# =============================================================================
class CameraTroublePage(_LivePage):
    """Says in plain words what is wrong with the camera and offers to try again."""

    retry_requested = Signal()
    home_requested = Signal()

    def __init__(
        self, backdrop: TunerBackdrop, *, font_heading: str, font_body: str, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(backdrop, parent)
        self._font_big = font_heading
        self._font_body = font_body
        self.screen = CAMERA_TROUBLES["missing"]
        self.btn_retry = QPushButton("Tentar de novo", self)
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_retry.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.btn_retry.setStyleSheet(
            f"QPushButton {{ font-family: '{font_heading}'; font-size: 16px; font-weight: 600; color: #FFFFFF;"
            f" background: {PALETTE['ps_blue']}; border: 2px solid transparent; border-radius: 12px; padding: 0 30px; }}"
            f"QPushButton:hover {{ background: {PALETTE['ps_blue_hover']}; }}"
            f"QPushButton:pressed {{ background: {PALETTE['ps_blue_active']}; }}"
            "QPushButton:focus { border-color: #FFFFFF; }"
        )
        self.btn_retry.clicked.connect(self.retry_requested)
        self.btn_home = _ghost_button("Voltar ao início", self, font_heading)
        self.btn_home.clicked.connect(self.home_requested)
        holder = QWidget(self)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        self.btn_retry.setFixedHeight(50)
        row.addWidget(self.btn_retry)
        row.addWidget(self.btn_home)
        self._buttons = holder

    def set_trouble(self, kind: str) -> None:
        self.screen = CAMERA_TROUBLES.get(kind, CAMERA_TROUBLES["silent"])
        self.setAccessibleName(f"{self.screen.title}. {self.screen.body}")
        self.update()

    def handle_key(self, key: int) -> bool:
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.btn_retry.click()
            return True
        return False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        size = self._buttons.sizeHint()
        self._buttons.setGeometry(
            QRect((self.width() - size.width()) // 2, int(self.height() * 0.68), size.width(), size.height())
        )

    def paintEvent(self, _event) -> None:
        w, h = self.width(), self.height()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._backdrop.paint(painter, w, h, self.devicePixelRatioF())
        _paint_message(painter, self.screen, w, h, big_family=self._font_big, body_family=self._font_body, center=0.44)
        painter.end()


# =============================================================================
# PROGRESS LINE
# =============================================================================
class StepProgress(QWidget):
    """Thin line of segments: done, current and still to come."""

    def __init__(self, count: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._count = int(count)
        self._position = 0.0
        self.step = 0
        self.setFixedSize(self._count * 54 + (self._count - 1) * 8, 12)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(STAGE_FADE_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._anim.valueChanged.connect(self._on_position)

    def set_step(self, step: int) -> None:
        """`step` counts from 0; every segment up to it is filled."""
        self.step = max(0, min(self._count - 1, int(step)))
        self.setAccessibleName(f"Etapa {self.step + 1} de {self._count}")
        self._anim.stop()
        self._anim.setStartValue(self._position)
        self._anim.setEndValue(float(self.step + 1))
        self._anim.start()

    def _on_position(self, value) -> None:
        self._position = float(value)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        y, thick = (self.height() - 4.0) * 0.5, 4.0
        for i in range(self._count):
            x = i * 62.0
            painter.setBrush(QColor(PALETTE["slider_groove"]))
            painter.drawRoundedRect(QRectF(x, y, 54.0, thick), 2.0, 2.0)
            filled = max(0.0, min(1.0, self._position - i))
            if filled > 0.0:
                current = max(0.0, min(1.0, 1.0 - (self._position - (i + 1))))
                painter.setBrush(_mix(QColor(PALETTE["ps_blue_border"]), QColor("#5AA2FF"), current))
                painter.drawRoundedRect(QRectF(x, y, max(thick, 54.0 * filled), thick), 2.0, 2.0)
        painter.end()


__all__ = [
    "CAMERA_TROUBLES",
    "CameraTroublePage",
    "FadeStack",
    "HomeCard",
    "HomePage",
    "ROOM_FOR",
    "Screen",
    "StepProgress",
    "TUTORIAL_SCREENS",
    "TunerBackdrop",
    "TutorialPage",
    "WAITING_SCREEN",
    "camera_trouble_kind",
    "reading_time_ms",
    "report_in_portuguese",
    "ui_scale",
]
