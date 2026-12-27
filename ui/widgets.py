"""
Reusable custom Qt 6 widgets and High-DPI image utilities for Legacy PSCam Sensor.
"""
import math
from typing import Dict, List, Optional, Sequence

from PySide6.QtCore import (
    Qt, QPropertyAnimation, QEasingCurve, QPoint, QPointF, QRectF, QSize, Signal, QParallelAnimationGroup,
    QAbstractAnimation,
)
from PySide6.QtWidgets import (
    QWidget, QStackedWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QCheckBox, QComboBox, QSizePolicy
)
from PySide6.QtGui import QPixmap, QImage, QPainter, QPainterPath, QColor, QPen

from ui.theme import PALETTE, is_dark_mode


def pil_to_qpixmap(pil_img, dpr: float = 4.0) -> QPixmap:
    """Converts a Pillow RGBA Image to a Qt QPixmap with explicit stride, deep copy, and High-DPI devicePixelRatio."""
    if pil_img is None:
        return QPixmap()
    img_rgba = pil_img.convert("RGBA")
    data = img_rgba.tobytes("raw", "RGBA")
    qimg = QImage(
        data,
        img_rgba.width,
        img_rgba.height,
        img_rgba.width * 4,
        QImage.Format.Format_RGBA8888
    ).copy()
    pm = QPixmap.fromImage(qimg)
    if dpr > 1.0:
        pm.setDevicePixelRatio(dpr)
    return pm


class SlidingStackedWidget(QStackedWidget):
    """
    QStackedWidget featuring hardware-friendly sliding animations between pages
    with cubic easing curves.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_animating = False
        self.anim_group: Optional[QParallelAnimationGroup] = None
        self._anim_target_index: int = -1
        self._anim_from_widget: Optional[QWidget] = None
        self._anim_to_widget: Optional[QWidget] = None

    def slide_to_index(self, index: int, duration: int = 240) -> bool:
        if index < 0 or index >= self.count():
            return False
        if index == self.currentIndex() and not self._is_animating:
            return True

        # Finish any in-flight transition cleanly so rapid tab clicks never desync tab & page
        if self._is_animating and self.anim_group is not None:
            prev_group = self.anim_group
            prev_target = self._anim_target_index
            prev_from = self._anim_from_widget
            prev_to = self._anim_to_widget
            self.anim_group = None
            self._is_animating = False
            self._anim_target_index = -1
            self._anim_from_widget = None
            self._anim_to_widget = None
            try:
                prev_group.finished.disconnect()
            except Exception:
                pass
            try:
                prev_group.stop()
            except Exception:
                pass
            if prev_target >= 0:
                self.setCurrentIndex(prev_target)
            if prev_from is not None and prev_from is not prev_to:
                prev_from.hide()
                prev_from.move(0, 0)
            if prev_to is not None:
                prev_to.move(0, 0)
            if index == self.currentIndex():
                return True

        current_idx = self.currentIndex()
        next_widget = self.widget(index)
        current_widget = self.widget(current_idx)

        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            self.setCurrentIndex(index)
            return True

        offset = w if index > current_idx else -w

        next_widget.setGeometry(offset, 0, w, h)
        next_widget.show()
        next_widget.raise_()

        self._is_animating = True
        self._anim_target_index = index
        self._anim_from_widget = current_widget
        self._anim_to_widget = next_widget

        group = QParallelAnimationGroup(self)
        anim_next = QPropertyAnimation(next_widget, b"pos", group)
        anim_next.setDuration(duration)
        anim_next.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_next.setStartValue(QPoint(offset, 0))
        anim_next.setEndValue(QPoint(0, 0))

        anim_curr = QPropertyAnimation(current_widget, b"pos", group)
        anim_curr.setDuration(duration)
        anim_curr.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_curr.setStartValue(QPoint(0, 0))
        anim_curr.setEndValue(QPoint(-offset, 0))

        group.addAnimation(anim_next)
        group.addAnimation(anim_curr)
        self.anim_group = group

        def on_finished():
            if self.anim_group is not group:
                return
            self.setCurrentIndex(index)
            if current_widget is not next_widget:
                current_widget.hide()
                current_widget.move(0, 0)
            next_widget.move(0, 0)
            self.anim_group = None
            self._is_animating = False
            self._anim_target_index = -1
            self._anim_from_widget = None
            self._anim_to_widget = None

        group.finished.connect(on_finished)
        group.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
        return True


class FestiveSidebarFrame(QFrame):
    """Sidebar container with a subtle, low-opacity holiday backdrop."""

    @staticmethod
    def _draw_snowflake(painter: QPainter, cx: float, cy: float, radius: float, color: QColor) -> None:
        pen = QPen(color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(6):
            angle = math.radians(i * 60.0 - 90.0)
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            ex = cx + cos_a * radius
            ey = cy + sin_a * radius
            painter.drawLine(QPointF(cx, cy), QPointF(ex, ey))
            if radius >= 7.0:
                bx = cx + cos_a * (radius * 0.58)
                by = cy + sin_a * (radius * 0.58)
                twig = radius * 0.30
                for delta in (-40.0, 40.0):
                    a2 = angle + math.radians(delta)
                    painter.drawLine(
                        QPointF(bx, by),
                        QPointF(bx + math.cos(a2) * twig, by + math.sin(a2) * twig),
                    )

    @staticmethod
    def _draw_gift_box(
        painter: QPainter,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: QColor,
        stroke: QColor,
    ) -> None:
        """Draws a minimalist gift box with cross ribbon and small bow."""
        pen = QPen(stroke, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(fill)

        # Box body
        body = QPainterPath()
        body.addRoundedRect(x, y, width, height, 2.5, 2.5)
        painter.drawPath(body)

        # Vertical & horizontal ribbons
        mid_x = x + width * 0.5
        mid_y = y + height * 0.45
        painter.drawLine(QPointF(mid_x, y), QPointF(mid_x, y + height))
        painter.drawLine(QPointF(x, mid_y), QPointF(x + width, mid_y))

        # Minimalist twin-loop bow on top
        bow_w = width * 0.28
        bow_h = max(3.5, height * 0.24)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        left_loop = QPainterPath()
        left_loop.moveTo(mid_x, y)
        left_loop.cubicTo(mid_x - bow_w, y - bow_h * 1.4, mid_x - bow_w * 1.3, y + 1.0, mid_x, y)
        painter.drawPath(left_loop)

        right_loop = QPainterPath()
        right_loop.moveTo(mid_x, y)
        right_loop.cubicTo(mid_x + bow_w, y - bow_h * 1.4, mid_x + bow_w * 1.3, y + 1.0, mid_x, y)
        painter.drawPath(right_loop)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        w = float(self.width())
        h = float(self.height())
        if w < 120 or h < 200:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Minimalist 3-tier Christmas tree silhouette in the bottom-right backdrop
        tx = w - 58.0
        base_y = h - 18.0
        tree_fill = QColor(142, 142, 147, 26)
        tree_stroke = QColor(142, 142, 147, 44)

        tree_path = QPainterPath()
        # Top tier
        tree_path.moveTo(tx, base_y - 108.0)
        tree_path.lineTo(tx + 20.0, base_y - 76.0)
        tree_path.lineTo(tx + 10.0, base_y - 76.0)
        # Middle tier
        tree_path.lineTo(tx + 30.0, base_y - 44.0)
        tree_path.lineTo(tx + 17.0, base_y - 44.0)
        # Bottom tier
        tree_path.lineTo(tx + 40.0, base_y - 12.0)
        tree_path.lineTo(tx - 40.0, base_y - 12.0)
        tree_path.lineTo(tx - 17.0, base_y - 44.0)
        tree_path.lineTo(tx - 30.0, base_y - 44.0)
        tree_path.lineTo(tx - 10.0, base_y - 76.0)
        tree_path.lineTo(tx - 20.0, base_y - 76.0)
        tree_path.closeSubpath()

        painter.setPen(QPen(tree_stroke, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(tree_fill)
        painter.drawPath(tree_path)

        # Trunk
        trunk_path = QPainterPath()
        trunk_path.addRoundedRect(tx - 6.0, base_y - 12.0, 12.0, 12.0, 2.0, 2.0)
        painter.drawPath(trunk_path)

        # Small 4-point star above the treetop
        sx, sy = tx, base_y - 117.0
        star = QPainterPath()
        star.moveTo(sx, sy - 6.0)
        star.lineTo(sx + 2.0, sy - 2.0)
        star.lineTo(sx + 6.0, sy)
        star.lineTo(sx + 2.0, sy + 2.0)
        star.lineTo(sx, sy + 6.0)
        star.lineTo(sx - 2.0, sy + 2.0)
        star.lineTo(sx - 6.0, sy)
        star.lineTo(sx - 2.0, sy - 2.0)
        star.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(142, 142, 147, 54))
        painter.drawPath(star)

        # Small gifts tucked on the left side of the tree base
        self._draw_gift_box(painter, tx - 64.0, base_y - 19.0, 20.0, 19.0, tree_fill, tree_stroke)
        self._draw_gift_box(painter, tx - 86.0, base_y - 13.0, 16.0, 13.0, tree_fill, tree_stroke)

        # Subtle geometric snowflakes: 2 near the brand title + cluster around the tree
        flakes = (
            (w - 22.0, 22.0, 8.0, 42),
            (w - 46.0, 48.0, 5.5, 36),
            (w - 116.0, h - 104.0, 10.0, 46),
            (w - 24.0, h - 134.0, 8.0, 42),
            (w - 142.0, h - 56.0, 7.5, 38),
            (w - 92.0, h - 140.0, 5.5, 36),
            (w - 18.0, h - 72.0, 5.5, 38),
        )
        for fx, fy, rad, alpha in flakes:
            self._draw_snowflake(painter, fx, fy, rad, QColor(142, 142, 147, alpha))

        painter.end()


def _is_keyboard_focus(widget, event) -> bool:
    """True for Tab navigation. A window being opened also focuses its first widget, which must not show a ring."""
    return widget.window().isActiveWindow() and event.reason() in (
        Qt.FocusReason.TabFocusReason,
        Qt.FocusReason.BacktabFocusReason,
    )


class _KeyboardCardMixin:
    """Tab focus, Enter/Space activation and a visible focus ring for clickable QFrame cards."""

    _focus_radius = 11.0
    _kbd_focus = False

    def _init_keyboard(self, name: str) -> None:
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(name)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and not event.isAutoRepeat():
            self._activate()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        self._kbd_focus = _is_keyboard_focus(self, event)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._kbd_focus:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(QColor(PALETTE["text_main"]), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), self._focus_radius, self._focus_radius)
            painter.end()


class DeviceNavCard(_KeyboardCardMixin, QFrame):
    """
    Interactive rounded navigation card for the sidebar (PlayStation Camera / Standard Webcam / DualShock 4).
    Displays a crisp 38x26 icon on the left and two-line title/subtitle on the right.
    """
    clicked = Signal()

    def __init__(self, title: str, subtitle: str, font_heading: str, font_body: str, parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self._is_active = False
        self._badge_text = ""
        self._pix_act = QPixmap()
        self._pix_inact = QPixmap()

        self.setFixedHeight(58)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._init_keyboard(title)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        self.lbl_icon = QLabel(self)
        self.lbl_icon.setFixedSize(38, 26)
        self.lbl_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_icon.setStyleSheet("background: transparent; border: none;")
        layout.addWidget(self.lbl_icon)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)

        self.lbl_title = QLabel(title, self)
        self.lbl_badge = QLabel("", self)
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_badge.setVisible(False)
        title_row.addWidget(self.lbl_title)
        title_row.addWidget(self.lbl_badge)
        title_row.addStretch(1)

        self.lbl_sub = QLabel(subtitle, self)
        text_col.addLayout(title_row)
        text_col.addWidget(self.lbl_sub)
        layout.addLayout(text_col, stretch=1)

    def set_badge(self, text: str):
        self._badge_text = str(text or "").strip()
        self.lbl_badge.setText(self._badge_text)
        self.lbl_badge.setVisible(bool(self._badge_text))
        self._refresh_visuals(hovered=False)

    def set_icons(self, pix_act: QPixmap, pix_inact: QPixmap):
        self._pix_act = pix_act
        self._pix_inact = pix_inact
        self._refresh_visuals(hovered=False)

    def set_active(self, active: bool):
        self._is_active = active
        self._refresh_visuals(hovered=False)

    def refresh_theme(self):
        self._refresh_visuals(hovered=False)

    def _refresh_visuals(self, hovered: bool = False):
        if self._is_active:
            self.setStyleSheet(f"""
                DeviceNavCard {{
                    background-color: {PALETTE["ps_blue"]};
                    border: none;
                    border-radius: 11px;
                }}
            """)
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_white']}; background: transparent; border: none;"
            )
            self.lbl_badge.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 9px; font-weight: 700; "
                "color: #FFFFFF; background-color: rgba(255, 255, 255, 0.22); "
                "border: 1px solid rgba(255, 255, 255, 0.34); border-radius: 4px; padding: 1px 5px;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; color: {PALETTE['text_nav_sub_active']}; background: transparent; border: none;"
            )
            if not self._pix_act.isNull():
                self.lbl_icon.setPixmap(self._pix_act)
        else:
            bg = PALETTE["tab_gray_hover"] if hovered else "transparent"
            self.setStyleSheet(f"""
                DeviceNavCard {{
                    background-color: {bg};
                    border: none;
                    border-radius: 11px;
                }}
            """)
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
            badge_bg = "rgba(96, 165, 250, 0.18)" if is_dark_mode() else "rgba(0, 112, 209, 0.11)"
            badge_bd = "rgba(96, 165, 250, 0.36)" if is_dark_mode() else "rgba(0, 112, 209, 0.26)"
            badge_fg = "#93C5FD" if is_dark_mode() else PALETTE["ps_blue"]
            self.lbl_badge.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 9px; font-weight: 700; "
                f"color: {badge_fg}; background-color: {badge_bg}; "
                f"border: 1px solid {badge_bd}; border-radius: 4px; padding: 1px 5px;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
            if not self._pix_inact.isNull():
                self.lbl_icon.setPixmap(self._pix_inact)

    def enterEvent(self, event):
        if not self._is_active:
            self._refresh_visuals(hovered=True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._is_active:
            self._refresh_visuals(hovered=False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._activate()
        super().mousePressEvent(event)

    def _activate(self) -> None:
        self.clicked.emit()


class WeatherBalloonCard(_KeyboardCardMixin, QFrame):
    """
    Compact local-weather balloon placed above the sidebar Settings button.
    Mirrors `DeviceNavCard`'s rounded geometry and typography:
    - Top header: detected city name
    - Left: 38x28 crisp weather icon (sun, sun_cloud, cloud, wind, rain)
    - Right: current temperature + feels-like temperature
    Clicking refreshes local weather on demand.
    """

    clicked = Signal()

    def __init__(self, font_heading: str, font_body: str, parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self._weather_pixmaps: Dict[str, QPixmap] = {}
        self._condition: str = "sun_cloud"
        self._hovered: bool = False

        self.setFixedHeight(66)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._init_keyboard("Local Weather")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 7, 12, 7)
        outer.setSpacing(2)

        self.lbl_city = QLabel("Local Weather", self)
        self.lbl_city.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(self.lbl_city)

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(10)

        self.lbl_icon = QLabel(self)
        self.lbl_icon.setFixedSize(38, 28)
        self.lbl_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_icon.setStyleSheet("background: transparent; border: none;")
        body_row.addWidget(self.lbl_icon)

        temp_col = QVBoxLayout()
        temp_col.setContentsMargins(0, 0, 0, 0)
        temp_col.setSpacing(0)

        self.lbl_temp = QLabel("--°C", self)
        self.lbl_feels = QLabel("Loading weather...", self)
        temp_col.addWidget(self.lbl_temp)
        temp_col.addWidget(self.lbl_feels)
        body_row.addLayout(temp_col, stretch=1)

        outer.addLayout(body_row)
        self.setToolTip("Local weather — click to refresh")
        self._refresh_visuals(hovered=False)

    def set_icons(self, pixmaps: Dict[str, QPixmap]) -> None:
        self._weather_pixmaps = dict(pixmaps or {})
        self._apply_condition_icon()

    def set_loading(self) -> None:
        self.lbl_city.setText("Local Weather")
        self.lbl_temp.setText("--°C")
        self.lbl_feels.setText("Updating...")
        self._condition = "sun_cloud"
        self._apply_condition_icon()

    def set_weather(self, weather) -> None:
        if weather is None:
            self.set_unavailable()
            return
        city = str(getattr(weather, "city", "") or "Local Weather")
        temp_c = float(getattr(weather, "temp_c", 0.0))
        feels_c = float(getattr(weather, "feels_like_c", temp_c))
        condition = str(getattr(weather, "condition", "sun_cloud") or "sun_cloud")
        desc = str(getattr(weather, "description", "") or "").strip()
        wind_kmh = float(getattr(weather, "wind_kmh", 0.0))

        self.lbl_city.setText(city)
        self.lbl_temp.setText(f"{round(temp_c)}°C")
        self.lbl_feels.setText(f"Feels like {round(feels_c)}°C")
        self._condition = condition if condition in ("sun", "sun_cloud", "cloud", "wind", "rain") else "sun_cloud"
        self._apply_condition_icon()

        tip_parts = [city]
        if desc:
            tip_parts.append(desc)
        tip_parts.append(f"Wind {wind_kmh:.0f} km/h")
        self.setToolTip(" • ".join(tip_parts) + "\nClick to refresh")

    def set_unavailable(self) -> None:
        self.lbl_city.setText("Local Weather")
        self.lbl_temp.setText("--°C")
        self.lbl_feels.setText("Offline · Click to retry")
        self._condition = "cloud"
        self._apply_condition_icon()
        self.setToolTip("Could not load local weather — click to retry")

    def refresh_theme(self) -> None:
        self._refresh_visuals(hovered=self._hovered)
        self._apply_condition_icon()

    def _apply_condition_icon(self) -> None:
        pm = self._weather_pixmaps.get(self._condition) or self._weather_pixmaps.get("sun_cloud")
        if pm is not None and not pm.isNull():
            self.lbl_icon.setPixmap(pm)

    def _refresh_visuals(self, hovered: bool = False) -> None:
        self._hovered = hovered
        bg = PALETTE["bg_sidebar_btn_hover"] if hovered else PALETTE["bg_sidebar_btn"]
        border = PALETTE["input_border"] if hovered else PALETTE["border_subtle"]
        self.setStyleSheet(f"""
            WeatherBalloonCard {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 11px;
            }}
        """)
        self.lbl_city.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 700; "
            f"letter-spacing: 0.4px; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        self.lbl_temp.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: 700; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_feels.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )

    def enterEvent(self, event):
        self._refresh_visuals(hovered=True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._refresh_visuals(hovered=False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._activate()
        super().mousePressEvent(event)

    def _activate(self) -> None:
        self.clicked.emit()


class CalibPresetCard(_KeyboardCardMixin, QFrame):
    """Interactive card for calibration presets (Balanced, Competitive)."""
    clicked = Signal(str)

    def __init__(
        self,
        preset_id: str,
        pdata: Dict,
        font_heading: str,
        font_body: str,
        pix_act: Optional[QPixmap] = None,
        pix_inact: Optional[QPixmap] = None,
        parent=None
    ):
        super().__init__(parent)
        self.preset_id = preset_id
        self.pdata = pdata
        self.font_heading = font_heading
        self.font_body = font_body
        self.pix_act = pix_act or QPixmap()
        self.pix_inact = pix_inact or QPixmap()
        self._is_active = False

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(112)
        self._init_keyboard(str(pdata["title"]))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.lbl_icon = QLabel(self)
        self.lbl_icon.setFixedSize(15, 15)
        self.lbl_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_icon.setStyleSheet("background: transparent; border: none;")

        self.lbl_title = QLabel(pdata["title"], self)
        tag_text = pdata.get("tag", "")
        self.lbl_tag = QLabel(tag_text, self)
        if not tag_text:
            self.lbl_tag.setVisible(False)

        top_row.addWidget(self.lbl_icon)
        top_row.addWidget(self.lbl_title)
        top_row.addStretch()
        top_row.addWidget(self.lbl_tag)
        layout.addLayout(top_row)

        self.lbl_sub = QLabel(pdata["subtitle"], self)
        layout.addWidget(self.lbl_sub)

        self.lbl_desc = QLabel(pdata["desc"], self)
        self.lbl_desc.setWordWrap(True)
        layout.addWidget(self.lbl_desc, stretch=1)

        self.set_active(False)

    def set_icons(self, pix_act: Optional[QPixmap], pix_inact: Optional[QPixmap]):
        self.pix_act = pix_act or QPixmap()
        self.pix_inact = pix_inact or QPixmap()
        self.set_active(self._is_active, hovered=False)

    def refresh_theme(self):
        self.set_active(self._is_active, hovered=False)

    def set_active(self, active: bool, hovered: bool = False):
        self._is_active = active
        if active:
            has_icon = not self.pix_act.isNull()
            self.lbl_icon.setVisible(has_icon)
            if has_icon:
                self.lbl_icon.setPixmap(self.pix_act)
            bg = PALETTE["ps_blue_tint"]
            self.setStyleSheet(f"""
                CalibPresetCard {{
                    background-color: {bg};
                    border: 1.5px solid {PALETTE["ps_blue"]};
                    border-radius: 12px;
                }}
            """)
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
            self.lbl_tag.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 8px; font-weight: 600; color: #FFFFFF; background-color: {PALETTE['ps_blue']}; padding: 2px 7px; border-radius: 6px; border: none;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; color: {PALETTE['blue_dark']}; background: transparent; border: none;"
            )
            self.lbl_desc.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        else:
            has_icon = not self.pix_inact.isNull()
            self.lbl_icon.setVisible(has_icon)
            if has_icon:
                self.lbl_icon.setPixmap(self.pix_inact)
            bg = PALETTE["bg_card_hover"] if hovered else PALETTE["bg_card"]
            bdr = PALETTE["input_border"] if hovered else PALETTE["border_subtle"]
            self.setStyleSheet(f"""
                CalibPresetCard {{
                    background-color: {bg};
                    border: 1px solid {bdr};
                    border-radius: 12px;
                }}
            """)
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
            self.lbl_tag.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 8px; font-weight: 600; color: {PALETTE['text_muted']}; background-color: {PALETTE['input_bg']}; padding: 2px 7px; border-radius: 6px; border: none;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
            self.lbl_desc.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )

    def enterEvent(self, event):
        if not self._is_active:
            self.set_active(False, hovered=True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._is_active:
            self.set_active(False, hovered=False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._activate()
        super().mousePressEvent(event)

    def _activate(self) -> None:
        self.clicked.emit(self.preset_id)


class SettingBlock(QFrame):
    """
    Reusable rounded white settings block with title, optional word-wrapped subtitle,
    and dynamic minimum height so wrapped text never clips under High-DPI scaling.
    """
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        object_name: str = "settingBlock",
        font_heading: str = "",
        font_body: str = "",
        min_height: int = 90,
        spacing: int = 4,
        disabled_style: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._object_name = object_name
        self._font_heading = font_heading
        self._font_body = font_body
        self._disabled_style = disabled_style
        self.setObjectName(object_name)
        if min_height > 0:
            self.setMinimumHeight(min_height)

        self.content_layout = QVBoxLayout(self)
        self.content_layout.setContentsMargins(14, 11, 14, 11)
        self.content_layout.setSpacing(spacing)

        self.lbl_title = QLabel(title, self)
        self.content_layout.addWidget(self.lbl_title)

        self.lbl_subtitle: Optional[QLabel] = None
        if subtitle:
            self.lbl_subtitle = QLabel(subtitle, self)
            self.lbl_subtitle.setWordWrap(True)
            self.content_layout.addWidget(self.lbl_subtitle)

        self.refresh_theme()

    def refresh_theme(self):
        disabled_qss = ""
        if self._disabled_style:
            disabled_qss = f"""
            QFrame#{self._object_name}:disabled {{
                background-color: {PALETTE["input_bg"]};
                border-color: {PALETTE["border_subtle"]};
            }}
            """
        self.setStyleSheet(f"""
            QFrame#{self._object_name} {{
                background-color: {PALETTE["bg_card_subtle"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 12px;
            }}
            QFrame#{self._object_name}:hover {{
                background-color: {PALETTE["bg_card_hover"]};
                border-color: {PALETTE["input_border"]};
            }}
            {disabled_qss}
        """)
        self.lbl_title.setStyleSheet(
            f"font-family: '{self._font_heading}'; font-size: 11px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        if self.lbl_subtitle is not None:
            self.lbl_subtitle.setStyleSheet(
                f"font-family: '{self._font_body}'; font-size: 10.5px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )


class SegmentedControl(QFrame):
    """
    Modern Apple/PS5-inspired segmented pill selector.
    Renders crisp side-by-side options inside a subtle rounded track with a vibrant
    PlayStation Blue active pill.
    """
    indexChanged = Signal(int)

    def __init__(
        self,
        options: Sequence[str],
        *,
        tooltips: Optional[Sequence[str]] = None,
        font_heading: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._current_index = 0
        self._buttons: List[QPushButton] = []

        self.setObjectName("segmentedControl")
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        for idx, label in enumerate(options):
            btn = QPushButton(label, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(26)
            if tooltips and idx < len(tooltips) and tooltips[idx]:
                btn.setToolTip(tooltips[idx])
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_button_clicked(i))
            layout.addWidget(btn)
            self._buttons.append(btn)

        self.setCurrentIndex(0, emit=False)
        self.refresh_theme()

    def _on_button_clicked(self, index: int) -> None:
        if index == self._current_index:
            self._buttons[index].setChecked(True)
            return
        self.setCurrentIndex(index, emit=True)

    def currentIndex(self) -> int:
        return self._current_index

    def setCurrentIndex(self, index: int, *, emit: bool = False) -> None:
        if not self._buttons:
            return
        index = max(0, min(int(index), len(self._buttons) - 1))
        changed = index != self._current_index
        self._current_index = index
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == index)
        self._refresh_button_styles()
        if emit and changed:
            self.indexChanged.emit(index)

    def refresh_theme(self) -> None:
        self.setStyleSheet(f"""
            QFrame#segmentedControl {{
                background-color: {PALETTE["input_bg"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 9px;
            }}
        """)
        self._refresh_button_styles()

    def _refresh_button_styles(self) -> None:
        for i, btn in enumerate(self._buttons):
            if i == self._current_index:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: {PALETTE["ps_blue"]};
                        color: #FFFFFF;
                        font-family: '{self._font_heading}', sans-serif;
                        font-size: 11px;
                        font-weight: 600;
                        border: none;
                        border-radius: 6px;
                        padding: 0px 11px;
                    }}
                    QPushButton:hover {{
                        background-color: {PALETTE["ps_blue_hover"]};
                    }}
                """)
            else:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: transparent;
                        color: {PALETTE["text_muted"]};
                        font-family: '{self._font_heading}', sans-serif;
                        font-size: 11px;
                        font-weight: 600;
                        border: none;
                        border-radius: 6px;
                        padding: 0px 11px;
                    }}
                    QPushButton:hover {{
                        background-color: {PALETTE["tab_gray_hover"]};
                        color: {PALETTE["text_main"]};
                    }}
                """)


class ToggleSwitch(QCheckBox):
    """
    Modern iOS/macOS-style pill toggle switch.
    Subclasses QCheckBox so .isChecked(), .setChecked(), and .stateChanged remain
    100% API-compatible with standard checkbox handlers and tests.
    """
    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._track_w = 40
        self._track_h = 22
        self._hovered = False
        self._kbd_focus = False
        self.setFixedSize(self._track_w, self._track_h)
        if isinstance(parent, SettingRow):
            self.setAccessibleName(parent.lbl_title.text())

    def focusInEvent(self, event):
        self._kbd_focus = _is_keyboard_focus(self, event)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self._track_w, self._track_h)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def refresh_theme(self) -> None:
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self._track_w), float(self._track_h)
        radius = h / 2.0
        checked = self.isChecked()

        if checked:
            track_color = QColor(PALETTE["ps_blue_hover"] if self._hovered else PALETTE["ps_blue"])
            border_color = track_color
        else:
            track_color = QColor(PALETTE["tab_gray_hover"] if self._hovered else PALETTE["slider_groove"])
            border_color = QColor(PALETTE["input_border"])

        painter.setPen(QPen(border_color, 1.0))
        painter.setBrush(track_color)
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), radius, radius)
        if self._kbd_focus:
            painter.setPen(QPen(QColor(PALETTE["text_main"]), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(1.0, 1.0, w - 2.0, h - 2.0), radius - 1.0, radius - 1.0)

        knob_d = h - 6.0
        knob_x = (w - knob_d - 3.0) if checked else 3.0
        knob_y = 3.0

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))
        painter.end()


class SettingRow(QFrame):
    """
    Clean grouped settings row (macOS / PlayStation 5 style):
    Title + concise subtitle on the left, right-aligned interactive control on the right,
    with optional subtle hairline bottom divider and soft hover state.
    """
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        font_heading: str = "",
        font_body: str = "",
        show_divider: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._font_body = font_body
        self._show_divider = show_divider
        self.setObjectName("settingRow")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Inset wrapper aligns the rounded hover highlight cleanly inside the parent card's
        # 1px border & 14px corners without touching/clipping edges, while keeping content at 16px/12px.
        surface_wrap = QVBoxLayout()
        surface_wrap.setContentsMargins(6, 3, 6, 3)
        surface_wrap.setSpacing(0)

        self._row_surface = QFrame(self)
        self._row_surface.setObjectName("settingRowSurface")
        row_layout = QHBoxLayout(self._row_surface)
        row_layout.setContentsMargins(10, 9, 10, 9)
        row_layout.setSpacing(14)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.lbl_title = QLabel(title, self._row_surface)
        text_col.addWidget(self.lbl_title)

        self.lbl_subtitle: Optional[QLabel] = None
        if subtitle:
            self.lbl_subtitle = QLabel(subtitle, self._row_surface)
            self.lbl_subtitle.setWordWrap(True)
            text_col.addWidget(self.lbl_subtitle)

        self.text_layout = text_col
        row_layout.addLayout(text_col, stretch=1)

        self.control_layout = QHBoxLayout()
        self.control_layout.setContentsMargins(0, 0, 0, 0)
        self.control_layout.setSpacing(6)
        self.control_layout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_layout.addLayout(self.control_layout)

        surface_wrap.addWidget(self._row_surface)
        outer.addLayout(surface_wrap)

        self._divider: Optional[QFrame] = None
        if show_divider:
            div_wrap = QHBoxLayout()
            div_wrap.setContentsMargins(16, 0, 16, 0)
            div_wrap.setSpacing(0)
            self._divider = QFrame(self)
            self._divider.setFixedHeight(1)
            div_wrap.addWidget(self._divider)
            outer.addLayout(div_wrap)

        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.setStyleSheet("QFrame#settingRow { background: transparent; border: none; }")
        hover_bg = PALETTE["bg_card_hover"] if is_dark_mode() else PALETTE["input_bg"]
        self._row_surface.setStyleSheet(f"""
            QFrame#settingRowSurface {{
                background-color: transparent;
                border: none;
                border-radius: 9px;
            }}
            QFrame#settingRowSurface:hover {{
                background-color: {hover_bg};
            }}
        """)
        self.lbl_title.setStyleSheet(
            f"font-family: '{self._font_heading}'; font-size: 12px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        if self.lbl_subtitle is not None:
            self.lbl_subtitle.setStyleSheet(
                f"font-family: '{self._font_body}'; font-size: 10.5px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if self._divider is not None:
            self._divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")


class SyncedHiddenCombo(QComboBox):
    """
    Hidden QComboBox that mirrors programmatic setCurrentIndex() calls to a
    SegmentedControl or ToggleSwitch (even when blockSignals(True) is active),
    preserving 100% compatibility with existing handlers and tests.

    Optional `seg_to_combo`: maps segmented-control index -> combobox index
    (e.g. `[2, 0, 1]` for Gentle/Standard/High mapped to Standard/High/Gentle).
    """
    def __init__(
        self,
        target_control,
        *,
        toggle_checked_index: int = 0,
        seg_to_combo: Optional[Sequence[int]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._target_control = target_control
        self._toggle_checked_index = toggle_checked_index
        self._seg_to_combo = list(seg_to_combo) if seg_to_combo is not None else None
        self._combo_to_seg = (
            {combo_idx: seg_idx for seg_idx, combo_idx in enumerate(self._seg_to_combo)}
            if self._seg_to_combo is not None
            else None
        )
        self.setVisible(False)

    def segment_index_to_combo(self, seg_idx: int) -> int:
        if self._seg_to_combo is not None and 0 <= seg_idx < len(self._seg_to_combo):
            return self._seg_to_combo[seg_idx]
        return seg_idx

    def setCurrentIndex(self, index: int) -> None:
        super().setCurrentIndex(index)
        ctrl = self._target_control
        if ctrl is None:
            return
        if isinstance(ctrl, SegmentedControl):
            seg_idx = self._combo_to_seg.get(index, index) if self._combo_to_seg is not None else index
            ctrl.setCurrentIndex(seg_idx, emit=False)
        elif isinstance(ctrl, ToggleSwitch):
            ctrl.blockSignals(True)
            ctrl.setChecked(index == self._toggle_checked_index)
            ctrl.blockSignals(False)


class CardSectionHeader(QFrame):
    """
    Highlighted top header band for grouped settings cards:
    subtle tinted top surface, 4px PlayStation Blue vertical accent bar,
    bold 14.5px title, muted subtitle, optional right-side badge layout,
    and optional crisp bottom hairline divider.
    """
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        font_heading: str = "",
        font_body: str = "",
        show_divider: bool = True,
        subtitle_color_token: str = "text_muted",
        subtitle_bold: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._font_body = font_body
        self._show_divider = show_divider
        self._subtitle_color_token = subtitle_color_token
        self._subtitle_bold = subtitle_bold
        self.setObjectName("cardSectionHeader")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._band = QFrame(self)
        self._band.setObjectName("cardSectionHeaderBand")
        band_layout = QHBoxLayout(self._band)
        band_layout.setContentsMargins(16, 12, 16, 11)
        band_layout.setSpacing(10)

        self._accent = QFrame(self._band)
        self._accent.setFixedSize(4, 28)
        band_layout.addWidget(self._accent, alignment=Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)

        self.lbl_title = QLabel(title, self._band)
        text_col.addWidget(self.lbl_title)

        self.lbl_subtitle: Optional[QLabel] = None
        if subtitle:
            self.lbl_subtitle = QLabel(subtitle, self._band)
            self.lbl_subtitle.setWordWrap(True)
            text_col.addWidget(self.lbl_subtitle)

        band_layout.addLayout(text_col, stretch=1)

        self.right_layout = QHBoxLayout()
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(8)
        self.right_layout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        band_layout.addLayout(self.right_layout)

        outer.addWidget(self._band)

        self._divider: Optional[QFrame] = None
        if show_divider:
            self._divider = QFrame(self)
            self._divider.setFixedHeight(1)
            outer.addWidget(self._divider)

        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.setStyleSheet("QFrame#cardSectionHeader { background: transparent; border: none; }")
        bottom_radius = "0px" if self._show_divider else "13px"
        self._band.setStyleSheet(f"""
            QFrame#cardSectionHeaderBand {{
                background-color: {PALETTE["bg_card_subtle"]};
                border: none;
                border-top-left-radius: 13px;
                border-top-right-radius: 13px;
                border-bottom-left-radius: {bottom_radius};
                border-bottom-right-radius: {bottom_radius};
            }}
        """)
        self._accent.setStyleSheet(
            f"background-color: {PALETTE['ps_blue']}; border: none; border-radius: 2px;"
        )
        self.lbl_title.setStyleSheet(
            f"font-family: '{self._font_heading}'; font-size: 14.5px; font-weight: 700; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        if self.lbl_subtitle is not None:
            weight = "600" if self._subtitle_bold else "400"
            sub_col = PALETTE.get(self._subtitle_color_token, PALETTE["text_muted"])
            self.lbl_subtitle.setStyleSheet(
                f"font-family: '{self._font_body}'; font-size: 11px; font-weight: {weight}; "
                f"color: {sub_col}; background: transparent; border: none;"
            )
        if self._divider is not None:
            self._divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")

