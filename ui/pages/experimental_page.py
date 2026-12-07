"""
Full-Window Experimental Features View — Legacy PSCam Sensor (Qt 6).
Embedded inside the main window's root stack (matching CreditsInfoPage navigation
with a bottom-left '<' back button), styled with the clean card & SettingBlock
design used in standard tabs like Tracking.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import SettingBlock


class ExperimentalPage(QWidget):
    """Full-window Experimental settings view embedded in the main window's root stack."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        dark_mode_enabled: bool = False,
        gpu_accel_enabled: bool = False,
        on_dark_mode_toggled: Optional[Callable[[bool], None]] = None,
        on_gpu_accel_toggled: Optional[Callable[[bool], None]] = None,
        on_back: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_dark_mode_toggled = on_dark_mode_toggled
        self._on_gpu_accel_toggled = on_gpu_accel_toggled
        self._on_back = on_back
        self._gpu_status_tone: str = "neutral"

        self.setObjectName("experimentalPage")
        self._build_ui(
            dark_mode_enabled=bool(dark_mode_enabled),
            gpu_accel_enabled=bool(gpu_accel_enabled),
        )
        self.refresh_theme()

    def _build_ui(self, dark_mode_enabled: bool = False, gpu_accel_enabled: bool = False) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setObjectName("experimentalScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.viewport().setStyleSheet("background: transparent; border: none;")

        scroll_host = QWidget()
        scroll_host.setStyleSheet("background: transparent;")
        host_lay = QHBoxLayout(scroll_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.addStretch(1)

        col_widget = QWidget(scroll_host)
        col_widget.setMaximumWidth(740)
        col_widget.setStyleSheet("background: transparent;")
        col = QVBoxLayout(col_widget)
        col.setContentsMargins(4, 4, 8, 8)
        col.setSpacing(14)

        # Hero Header (same Kanit brand typography as main window & Credits)
        header_box = QVBoxLayout()
        header_box.setSpacing(3)

        self.lbl_hero_title = QLabel("Experimental", col_widget)
        header_box.addWidget(self.lbl_hero_title)

        self.lbl_hero_sub = QLabel(
            "Early features and upcoming additions to try out. You can toggle any option on or off anytime.",
            col_widget,
        )
        self.lbl_hero_sub.setWordWrap(True)
        header_box.addWidget(self.lbl_hero_sub)
        col.addLayout(header_box)

        # Subtle Experimental Notice Banner
        self.exp_warn_box = QFrame(col_widget)
        warn_layout = QHBoxLayout(self.exp_warn_box)
        warn_layout.setContentsMargins(14, 11, 14, 11)
        warn_layout.setSpacing(10)

        self.lbl_warn_icon = QLabel("!", self.exp_warn_box)
        self.lbl_warn_icon.setFixedSize(20, 20)
        self.lbl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_warn_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_warn_text = QLabel(
            "These options are still being refined and may change in future updates.",
            self.exp_warn_box,
        )
        self.lbl_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_warn_text, stretch=1)
        col.addWidget(self.exp_warn_box)

        # Main Card (standard Tracking-tab card + SettingBlock design)
        self.appearance_card = QFrame(col_widget)
        self.appearance_card.setProperty("class", "card")
        card_layout = QVBoxLayout(self.appearance_card)
        card_layout.setContentsMargins(16, 16, 16, 16)
        card_layout.setSpacing(12)

        self.lbl_section_title = QLabel("Interface & Appearance", self.appearance_card)
        card_layout.addWidget(self.lbl_section_title)

        self.dark_mode_block = SettingBlock(
            "Dark Mode",
            "Switch the entire application to a dark theme UI",
            object_name="darkModeBlock",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=84,
            spacing=8,
            parent=self.appearance_card,
        )
        self.chk_dark_mode = QCheckBox("Enable Dark Mode", self.dark_mode_block)
        self.chk_dark_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_dark_mode.setChecked(dark_mode_enabled)
        self.chk_dark_mode.toggled.connect(self._handle_dark_mode_toggled)
        self.dark_mode_block.content_layout.addWidget(self.chk_dark_mode)

        card_layout.addWidget(self.dark_mode_block)
        col.addWidget(self.appearance_card)

        # Card 2 — Performance & Hardware (GPU Acceleration)
        self.perf_card = QFrame(col_widget)
        self.perf_card.setProperty("class", "card")
        perf_layout = QVBoxLayout(self.perf_card)
        perf_layout.setContentsMargins(16, 16, 16, 16)
        perf_layout.setSpacing(12)

        self.lbl_perf_section_title = QLabel("Performance & Hardware", self.perf_card)
        perf_layout.addWidget(self.lbl_perf_section_title)

        self.gpu_accel_block = SettingBlock(
            "GPU Camera Assist (5th Thread)",
            "Runs a lightweight background OpenCL thread in parallel with pose tracking to prepare camera BGRA frames without blocking the CPU or saturating integrated GPUs (30 Hz Eco Cap on iGPUs).",
            object_name="gpuAccelBlock",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=112,
            spacing=8,
            parent=self.perf_card,
        )
        self.chk_gpu_accel = QCheckBox("Enable GPU Camera Assist (5th Thread)", self.gpu_accel_block)
        self.chk_gpu_accel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chk_gpu_accel.setChecked(gpu_accel_enabled)
        self.chk_gpu_accel.toggled.connect(self._handle_gpu_accel_toggled)
        self.gpu_accel_block.content_layout.addWidget(self.chk_gpu_accel)

        self.lbl_gpu_status = QLabel("Detecting GPU hardware...", self.gpu_accel_block)
        self.lbl_gpu_status.setWordWrap(True)
        self.gpu_accel_block.content_layout.addWidget(self.lbl_gpu_status)

        perf_layout.addWidget(self.gpu_accel_block)
        col.addWidget(self.perf_card)

        col.addStretch()
        host_lay.addWidget(col_widget, 10)
        host_lay.addStretch(1)

        scroll.setWidget(scroll_host)
        outer.addWidget(scroll, 1)

        # Bottom-left '<' Back button (matching Open Logs Folder & CreditsInfoPage)
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self.btn_back = QPushButton("<", self)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_back is not None:
            self.btn_back.clicked.connect(self._on_back)
        footer.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        footer.addStretch()
        outer.addLayout(footer)

    def _handle_dark_mode_toggled(self, checked: bool) -> None:
        if self._on_dark_mode_toggled is not None:
            self._on_dark_mode_toggled(bool(checked))

    def _handle_gpu_accel_toggled(self, checked: bool) -> None:
        if self._on_gpu_accel_toggled is not None:
            self._on_gpu_accel_toggled(bool(checked))

    def set_dark_mode_checked(self, checked: bool) -> None:
        """Synchronizes checkbox state without re-emitting toggle callback."""
        prev = self.chk_dark_mode.blockSignals(True)
        self.chk_dark_mode.setChecked(bool(checked))
        self.chk_dark_mode.blockSignals(prev)

    def set_gpu_accel_checked(self, checked: bool) -> None:
        """Synchronizes GPU Acceleration checkbox without re-emitting toggle callback."""
        prev = self.chk_gpu_accel.blockSignals(True)
        self.chk_gpu_accel.setChecked(bool(checked))
        self.chk_gpu_accel.blockSignals(prev)

    def set_gpu_status(self, tone: str, text: str) -> None:
        """Updates the live GPU hardware & backend status pill inside the GPU Acceleration block."""
        self._gpu_status_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        self.lbl_gpu_status.setText(str(text))
        self._style_gpu_status_pill()

    def _style_gpu_status_pill(self) -> None:
        tone = getattr(self, "_gpu_status_tone", "neutral")
        if tone == "ok":
            bg, fg, bdr = PALETTE["status_ok_bg"], PALETTE["status_ok"], PALETTE["status_ok_border"]
        elif tone == "warn":
            bg, fg, bdr = PALETTE["status_warn_bg"], PALETTE["status_warn"], PALETTE["status_warn_border"]
        else:
            bg, fg, bdr = PALETTE["input_bg"], PALETTE["text_muted"], PALETTE["border_subtle"]
        self.lbl_gpu_status.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {bdr}; "
            f"border-radius: 8px; padding: 6px 10px;"
        )

    def refresh_theme(self) -> None:
        """Refreshes all colors and child blocks from the active PALETTE."""
        dark = is_dark_mode()
        self.setStyleSheet(
            f"""
            QWidget#experimentalPage {{
                background-color: {PALETTE["bg_window"]};
                color: {PALETTE["text_main"]};
                font-family: '{self.font_body}';
            }}
            QScrollArea#experimentalScroll {{
                background: transparent;
                border: none;
            }}
            """
        )
        self.lbl_hero_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        self.lbl_hero_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 13px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.exp_warn_box.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PALETTE["status_warn_bg"]};
                border: 1px solid {PALETTE["status_warn_border"]};
                border-radius: 12px;
            }}
            """
        )
        self.lbl_warn_icon.setStyleSheet(
            f"font-size: 11px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
            f"background-color: {PALETTE['status_warn']}; border-radius: 10px; border: none;"
        )
        warn_text_col = "#FCD34D" if dark else "#92400E"
        self.lbl_warn_text.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11.5px; font-weight: 500; "
            f"color: {warn_text_col}; background: transparent; border: none;"
        )
        self.lbl_section_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_perf_section_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.dark_mode_block.refresh_theme()
        self.gpu_accel_block.refresh_theme()
        self._style_gpu_status_pill()
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )


__all__ = ["ExperimentalPage"]
