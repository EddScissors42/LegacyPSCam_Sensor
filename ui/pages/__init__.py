"""
Declarative Qt 6 Page Builders package for Legacy PSCam Sensor UI.
Separates the layout construction of navigation pages into focused modules:
- video_page.py:        Page 0 — Video Settings (PS4 Camera, Webcam, Phone Camera / Unified WebApp, Display)
- tracking_page.py:     Page 1 — Tracking & Motion Profiles (1P/2P, Auto-Height, Advanced Drawer)
- ds4_page.py:          Page 2 — DualShock 4 Controller Settings & PlayStation Move Bridge
- phone_ctrl_page.py:   Page 3 — Phone Controller (iOS/Android Wi-Fi IMU -> PS Move ZCM2)
- settings_page.py:     Full-Window Settings View (root_stack index 1: General, Experimental, About)
- experimental_page.py: Experimental tab embedded inside SettingsPage (Dark Mode, GPU Assist, Unified WebApp)
"""
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QWidget, QPushButton, QFrame, QScrollArea

from ui.theme import PALETTE
from ui.pages.video_page import UIVideoPageMixin
from ui.pages.tracking_page import UITrackingPageMixin
from ui.pages.calibration_page import UICalibrationPageMixin
from ui.pages.experimental_page import ExperimentalPage
from ui.pages.settings_page import SettingsPage
from ui.pages.ds4_page import UIDS4PageMixin
from ui.pages.phone_ctrl_page import UIPhoneCtrlPageMixin


class UIPagesMixin(
    UIVideoPageMixin,
    UITrackingPageMixin,
    UICalibrationPageMixin,
    UIDS4PageMixin,
    UIPhoneCtrlPageMixin,
):
    """
    Unified page-builder mixin for LegacySensorQtGUI.
    Keeps declarative widget trees decoupled from window event handlers and hardware threads.
    """

    def _create_scroll_page(self, page_widget: QWidget) -> QScrollArea:
        """Wraps a page widget into a clean, smooth, borderless scroll area."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        # Scoped to the viewport: an unscoped sheet cascades and strips borders from every child
        scroll.viewport().setStyleSheet(
            "QWidget#qt_scrollarea_viewport { background: transparent; border: none; }"
        )
        scroll.setWidget(page_widget)
        return scroll

    def _reload_button_stylesheet(self) -> str:
        return f"""
            QPushButton {{
                background-color: {PALETTE["blue_pastel"]};
                color: {PALETTE["ps_blue"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 13px;
                font-weight: bold;
                border: 1px solid {PALETTE["input_border"]};
                border-radius: 6px;
                padding: 0px;
            }}
            QPushButton:hover {{
                background-color: {PALETTE["blue_pastel_hover"]};
                border-color: {PALETTE["ps_blue"]};
            }}
            QPushButton:pressed {{
                background-color: {PALETTE["ps_blue_tint_hover"]};
            }}
            QPushButton:disabled {{
                background-color: {PALETTE["input_bg"]};
                color: {PALETTE["text_muted"]};
                border-color: {PALETTE["border_subtle"]};
            }}
        """

    def _create_reload_button(self, parent: QWidget, tooltip: str, on_click) -> QPushButton:
        """Creates a crisp, unclipped square icon button using assets/icons/reload.svg."""
        btn = QPushButton("", parent)
        btn.setFixedSize(34, 32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        btn.setIcon(getattr(self, "icon_reload", QIcon()))
        btn.setIconSize(QSize(15, 15))
        btn.setStyleSheet(self._reload_button_stylesheet())
        btn.clicked.connect(on_click)
        if not hasattr(self, "_reload_buttons"):
            self._reload_buttons = []
        self._reload_buttons.append(btn)
        return btn

    def _refresh_page_themes(self) -> None:
        """Refreshes inline theme styles across Video, Tracking, and DualShock 4 pages."""
        if hasattr(self, "_refresh_video_page_theme"):
            self._refresh_video_page_theme()
        if hasattr(self, "_refresh_tracking_page_theme"):
            self._refresh_tracking_page_theme()
        if hasattr(self, "_refresh_calibration_page_theme"):
            self._refresh_calibration_page_theme()
        if hasattr(self, "_refresh_ds4_page_theme"):
            self._refresh_ds4_page_theme()
        if hasattr(self, "_refresh_phone_ctrl_page_theme"):
            self._refresh_phone_ctrl_page_theme()


__all__ = [
    "UIPagesMixin",
    "UIVideoPageMixin",
    "UITrackingPageMixin",
    "UICalibrationPageMixin",
    "ExperimentalPage",
    "SettingsPage",
    "UIDS4PageMixin",
    "UIPhoneCtrlPageMixin",
]
