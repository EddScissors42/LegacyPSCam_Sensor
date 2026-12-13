"""
Reusable custom Qt 6 widgets and High-DPI image utilities for Legacy PSCam Sensor.
"""
from typing import Dict, Optional

from PySide6.QtCore import (
    Qt, QPropertyAnimation, QEasingCurve, QPoint, Signal, QParallelAnimationGroup, QAbstractAnimation
)
from PySide6.QtWidgets import (
    QWidget, QStackedWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel
)
from PySide6.QtGui import QPixmap, QImage

from ui.theme import PALETTE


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


class DeviceNavCard(QFrame):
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
        self._pix_act = QPixmap()
        self._pix_inact = QPixmap()

        self.setFixedHeight(58)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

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

        self.lbl_title = QLabel(title, self)
        self.lbl_sub = QLabel(subtitle, self)
        text_col.addWidget(self.lbl_title)
        text_col.addWidget(self.lbl_sub)
        layout.addLayout(text_col, stretch=1)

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
            self.clicked.emit()
        super().mousePressEvent(event)


class CalibPresetCard(QFrame):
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
            self.clicked.emit(self.preset_id)
        super().mousePressEvent(event)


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

