"""
Full-Window Experimental Features View — Legacy PSCam Sensor (Qt 6).
Embedded inside the main window's root stack (matching CreditsInfoPage navigation
with a bottom-left '<' back button), styled with the modernized grouped settings
cards, section headers, and toggle switches.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import CardSectionHeader, SettingRow, ToggleSwitch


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
        webapp_controller_enabled: bool = False,
        on_dark_mode_toggled: Optional[Callable[[bool], None]] = None,
        on_gpu_accel_toggled: Optional[Callable[[bool], None]] = None,
        on_webapp_controller_toggled: Optional[Callable[[bool], None]] = None,
        on_connect_phone_telemetry: Optional[Callable[[], None]] = None,
        on_disconnect_phone_telemetry: Optional[Callable[[], None]] = None,
        on_back: Optional[Callable[[], None]] = None,
        embedded: bool = False,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_dark_mode_toggled = on_dark_mode_toggled
        self._on_gpu_accel_toggled = on_gpu_accel_toggled
        self._on_webapp_controller_toggled = on_webapp_controller_toggled
        self._on_connect_phone_telemetry = on_connect_phone_telemetry
        self._on_disconnect_phone_telemetry = on_disconnect_phone_telemetry
        self._on_back = on_back
        self._embedded = bool(embedded)
        self._gpu_status_tone: str = "neutral"
        self._phone_telem_connected: bool = False
        self._phone_telem_tone: str = "neutral"
        self._exp_theme_widgets = []

        self.setObjectName("experimentalPage")
        self._build_ui(
            dark_mode_enabled=bool(dark_mode_enabled),
            gpu_accel_enabled=bool(gpu_accel_enabled),
            webapp_controller_enabled=bool(webapp_controller_enabled),
        )
        self.refresh_theme()

    def _build_ui(
        self,
        dark_mode_enabled: bool = False,
        gpu_accel_enabled: bool = False,
        webapp_controller_enabled: bool = False,
    ) -> None:
        outer = QVBoxLayout(self)
        if self._embedded:
            outer.setContentsMargins(0, 4, 0, 0)
            outer.setSpacing(0)
        else:
            outer.setContentsMargins(28, 22, 28, 18)
            outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setObjectName("experimentalScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # Scoped to the viewport: an unscoped sheet cascades and strips borders from every child
        scroll.viewport().setStyleSheet(
            "QWidget#qt_scrollarea_viewport { background: transparent; border: none; }"
        )

        scroll_host = QWidget()
        scroll_host.setObjectName("scrollHost")
        scroll_host.setStyleSheet("QWidget#scrollHost { background: transparent; }")
        host_lay = QHBoxLayout(scroll_host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.addStretch(1)

        col_widget = QWidget(scroll_host)
        col_widget.setMaximumWidth(740)
        col_widget.setObjectName("scrollColumn")
        col_widget.setStyleSheet("QWidget#scrollColumn { background: transparent; }")
        col = QVBoxLayout(col_widget)
        col.setContentsMargins(4, 4, 8, 8)
        col.setSpacing(14)

        # Hero Header
        header_box = QVBoxLayout()
        header_box.setSpacing(2)

        self.lbl_hero_title = QLabel("Experimental", col_widget)
        header_box.addWidget(self.lbl_hero_title)

        self.lbl_hero_sub = QLabel(
            "Early features you can toggle on or off anytime.",
            col_widget,
        )
        self.lbl_hero_sub.setWordWrap(True)
        header_box.addWidget(self.lbl_hero_sub)
        col.addLayout(header_box)

        # Compact Experimental Notice Banner
        self.exp_warn_box = QFrame(col_widget)
        warn_layout = QHBoxLayout(self.exp_warn_box)
        warn_layout.setContentsMargins(12, 9, 12, 9)
        warn_layout.setSpacing(9)

        self.lbl_warn_icon = QLabel("!", self.exp_warn_box)
        self.lbl_warn_icon.setFixedSize(18, 18)
        self.lbl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_warn_icon, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.lbl_warn_text = QLabel(
            "These options are still being refined and may change in future updates.",
            self.exp_warn_box,
        )
        self.lbl_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_warn_text, stretch=1)
        col.addWidget(self.exp_warn_box)

        # Card 1 — Interface & Appearance
        self.appearance_card = QFrame(col_widget)
        self.appearance_card.setProperty("class", "card")
        card_layout = QVBoxLayout(self.appearance_card)
        card_layout.setContentsMargins(0, 0, 0, 4)
        card_layout.setSpacing(0)

        hdr_app = CardSectionHeader(
            "Interface & Appearance",
            "Customize how Legacy PSCam Sensor looks",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.appearance_card,
        )
        self.lbl_section_title = hdr_app.lbl_title
        self._exp_theme_widgets.append(hdr_app)
        card_layout.addWidget(hdr_app)

        row_dark = SettingRow(
            "Dark Mode",
            "Switch the entire app to a dark obsidian theme",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.appearance_card,
        )
        self.chk_dark_mode = ToggleSwitch("", row_dark)
        self.chk_dark_mode.setChecked(dark_mode_enabled)
        self.chk_dark_mode.toggled.connect(self._handle_dark_mode_toggled)
        row_dark.control_layout.addWidget(self.chk_dark_mode)
        self.dark_mode_block = row_dark
        self._exp_theme_widgets.extend([row_dark, self.chk_dark_mode])
        card_layout.addWidget(row_dark)

        col.addWidget(self.appearance_card)

        # Card 2 — Performance & Hardware (GPU Assist)
        self.perf_card = QFrame(col_widget)
        self.perf_card.setProperty("class", "card")
        perf_layout = QVBoxLayout(self.perf_card)
        perf_layout.setContentsMargins(0, 0, 0, 12)
        perf_layout.setSpacing(0)

        hdr_perf = CardSectionHeader(
            "Performance & Hardware",
            "Hardware acceleration for camera video processing",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.perf_card,
        )
        self.lbl_perf_section_title = hdr_perf.lbl_title
        self._exp_theme_widgets.append(hdr_perf)
        perf_layout.addWidget(hdr_perf)

        row_gpu = SettingRow(
            "GPU Assist",
            "Offloads camera processing to your GPU to free up CPU",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.perf_card,
        )
        self.chk_gpu_accel = ToggleSwitch("", row_gpu)
        self.chk_gpu_accel.setChecked(gpu_accel_enabled)
        self.chk_gpu_accel.toggled.connect(self._handle_gpu_accel_toggled)
        row_gpu.control_layout.addWidget(self.chk_gpu_accel)
        self.gpu_accel_block = row_gpu
        self._exp_theme_widgets.extend([row_gpu, self.chk_gpu_accel])
        perf_layout.addWidget(row_gpu)

        gpu_status_wrap = QWidget(self.perf_card)
        gpu_status_lay = QHBoxLayout(gpu_status_wrap)
        gpu_status_lay.setContentsMargins(16, 2, 16, 0)
        self.lbl_gpu_status = QLabel("Detecting GPU hardware...", gpu_status_wrap)
        self.lbl_gpu_status.setWordWrap(True)
        gpu_status_lay.addWidget(self.lbl_gpu_status, stretch=1)
        perf_layout.addWidget(gpu_status_wrap)

        col.addWidget(self.perf_card)

        # Card — Pose Model (experimental RTMPose backend)
        self.pose_model_card = QFrame(col_widget)
        self.pose_model_card.setProperty("class", "card")
        pm_layout = QVBoxLayout(self.pose_model_card)
        pm_layout.setContentsMargins(0, 0, 0, 12)
        pm_layout.setSpacing(0)
        hdr_pm = CardSectionHeader(
            "Pose Model",
            "The neural network that finds your body in the camera image",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.pose_model_card,
        )
        self._exp_theme_widgets.append(hdr_pm)
        pm_layout.addWidget(hdr_pm)
        row_pm = SettingRow(
            "RTMPose",
            "Use RTMPose instead of MediaPipe (faster on many PCs, no 3D depth from the model). Applies on the next Start Tracking",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.pose_model_card,
        )
        self.chk_rtmpose = ToggleSwitch("", row_pm)
        self.chk_rtmpose.toggled.connect(self._handle_rtmpose_toggled)
        row_pm.control_layout.addWidget(self.chk_rtmpose)
        self.rtmpose_block = row_pm
        self._exp_theme_widgets.extend([row_pm, self.chk_rtmpose])
        pm_layout.addWidget(row_pm)
        pm_status_wrap = QWidget(self.pose_model_card)
        pm_status_lay = QHBoxLayout(pm_status_wrap)
        pm_status_lay.setContentsMargins(16, 2, 16, 0)
        self.lbl_rtmpose_status = QLabel("MediaPipe in use.", pm_status_wrap)
        self.lbl_rtmpose_status.setWordWrap(True)
        pm_status_lay.addWidget(self.lbl_rtmpose_status, stretch=1)
        pm_layout.addWidget(pm_status_wrap)
        self._rtmpose_status_tone = "neutral"
        self._on_rtmpose_toggled: Optional[Callable[[bool], None]] = None
        col.addWidget(self.pose_model_card)

        # Card 3 — Calibration & Telemetry (Temporary Phone IMU Reference Probe)
        self.phone_telem_card = QFrame(col_widget)
        self.phone_telem_card.setProperty("class", "card")
        pt_layout = QVBoxLayout(self.phone_telem_card)
        pt_layout.setContentsMargins(0, 0, 0, 12)
        pt_layout.setSpacing(0)

        hdr_pt = CardSectionHeader(
            "Calibration & Telemetry (Temporary)",
            "Record synchronized phone IMU data while playing with a camera",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.phone_telem_card,
        )
        self._exp_theme_widgets.append(hdr_pt)
        pt_layout.addWidget(hdr_pt)

        row_pt = SettingRow(
            "Phone IMU Reference",
            "Pair a phone in your hand to log session_telemetry_phone.csv alongside camera tracking",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.phone_telem_card,
        )
        self.btn_exp_phone_telem = QPushButton("Connect Phone", row_pt)
        self.btn_exp_phone_telem.setProperty("class", "btn_secondary")
        self.btn_exp_phone_telem.setFixedHeight(32)
        self.btn_exp_phone_telem.setMinimumWidth(124)
        self.btn_exp_phone_telem.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_exp_phone_telem.clicked.connect(self._handle_phone_telemetry_clicked)
        row_pt.control_layout.addWidget(self.btn_exp_phone_telem)
        self.phone_telem_block = row_pt
        self._exp_theme_widgets.append(row_pt)
        pt_layout.addWidget(row_pt)

        pt_status_wrap = QWidget(self.phone_telem_card)
        pt_status_lay = QHBoxLayout(pt_status_wrap)
        pt_status_lay.setContentsMargins(16, 2, 16, 0)
        self.lbl_phone_telem_status = QLabel(
            "Not connected — pair a phone, then switch to PlayStation Camera and press Start Tracking.",
            pt_status_wrap,
        )
        self.lbl_phone_telem_status.setWordWrap(True)
        pt_status_lay.addWidget(self.lbl_phone_telem_status, stretch=1)
        pt_layout.addWidget(pt_status_wrap)

        # Hidden from Experimental UI for now (keep backend hook available for future diagnostics)
        self.phone_telem_card.setVisible(False)
        col.addWidget(self.phone_telem_card)

        col.addStretch()
        host_lay.addWidget(col_widget, 10)
        host_lay.addStretch(1)

        scroll.setWidget(scroll_host)
        outer.addWidget(scroll, 1)

        # Bottom-left '<' Back button
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self.btn_back = QPushButton("<", self)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_back is not None:
            self.btn_back.clicked.connect(self._on_back)
        if self._embedded:
            self.btn_back.setVisible(False)
        else:
            footer.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
            footer.addStretch()
            outer.addLayout(footer)

    def _handle_dark_mode_toggled(self, checked: bool) -> None:
        if self._on_dark_mode_toggled is not None:
            self._on_dark_mode_toggled(bool(checked))

    def _handle_gpu_accel_toggled(self, checked: bool) -> None:
        if self._on_gpu_accel_toggled is not None:
            self._on_gpu_accel_toggled(bool(checked))

    def _handle_webapp_controller_toggled(self, checked: bool) -> None:
        if self._on_webapp_controller_toggled is not None:
            self._on_webapp_controller_toggled(bool(checked))

    def set_webapp_controller_checked(self, checked: bool) -> None:
        """Synchronizes WebApp Controller toggle without re-emitting toggle callback."""
        prev = self.chk_webapp_controller.blockSignals(True)
        self.chk_webapp_controller.setChecked(bool(checked))
        self.chk_webapp_controller.blockSignals(prev)

    def _handle_phone_telemetry_clicked(self) -> None:
        if self._phone_telem_connected:
            if self._on_disconnect_phone_telemetry is not None:
                self._on_disconnect_phone_telemetry()
        else:
            if self._on_connect_phone_telemetry is not None:
                self._on_connect_phone_telemetry()

    def set_phone_telemetry_status(self, connected: bool, text: str, tone: str = "neutral") -> None:
        """Updates the live Phone IMU Reference status pill and Connect/Disconnect button."""
        self._phone_telem_connected = bool(connected)
        self._phone_telem_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        btn_txt = "Disconnect" if self._phone_telem_connected else "Connect Phone"
        if self.btn_exp_phone_telem.text() != btn_txt:
            self.btn_exp_phone_telem.setText(btn_txt)
        if self.lbl_phone_telem_status.text() != str(text):
            self.lbl_phone_telem_status.setText(str(text))
        self._style_phone_telem_status_pill()

    def _style_phone_telem_status_pill(self) -> None:
        tone = getattr(self, "_phone_telem_tone", "neutral")
        if tone == "ok":
            bg, fg, bdr = PALETTE["status_ok_bg"], PALETTE["status_ok"], PALETTE["status_ok_border"]
        elif tone == "warn":
            bg, fg, bdr = PALETTE["status_warn_bg"], PALETTE["status_warn"], PALETTE["status_warn_border"]
        else:
            bg, fg, bdr = PALETTE["input_bg"], PALETTE["text_muted"], PALETTE["border_subtle"]
        self.lbl_phone_telem_status.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {bdr}; "
            f"border-radius: 8px; padding: 6px 10px;"
        )

    def set_dark_mode_checked(self, checked: bool) -> None:
        """Synchronizes toggle state without re-emitting toggle callback."""
        prev = self.chk_dark_mode.blockSignals(True)
        self.chk_dark_mode.setChecked(bool(checked))
        self.chk_dark_mode.blockSignals(prev)

    def set_gpu_accel_checked(self, checked: bool) -> None:
        """Synchronizes GPU Assist toggle without re-emitting toggle callback."""
        prev = self.chk_gpu_accel.blockSignals(True)
        self.chk_gpu_accel.setChecked(bool(checked))
        self.chk_gpu_accel.blockSignals(prev)

    def bind_rtmpose(self, checked: bool, on_toggled: Callable[[bool], None]) -> None:
        """Sets the RTMPose toggle state (without emitting) and the callback run when the user flips it."""
        self.set_rtmpose_checked(checked)
        self._on_rtmpose_toggled = on_toggled

    def _handle_rtmpose_toggled(self, checked: bool) -> None:
        if self._on_rtmpose_toggled is not None:
            self._on_rtmpose_toggled(bool(checked))

    def set_rtmpose_checked(self, checked: bool) -> None:
        prev = self.chk_rtmpose.blockSignals(True)
        self.chk_rtmpose.setChecked(bool(checked))
        self.chk_rtmpose.blockSignals(prev)

    def set_rtmpose_status(self, tone: str, text: str) -> None:
        self._rtmpose_status_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        self.lbl_rtmpose_status.setText(str(text))
        self._style_status_pill(self.lbl_rtmpose_status, self._rtmpose_status_tone)

    def set_gpu_status(self, tone: str, text: str) -> None:
        """Updates the live GPU hardware & backend status pill inside the GPU Assist card."""
        self._gpu_status_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        self.lbl_gpu_status.setText(str(text))
        self._style_gpu_status_pill()

    def _style_gpu_status_pill(self) -> None:
        self._style_status_pill(self.lbl_gpu_status, getattr(self, "_gpu_status_tone", "neutral"))

    def _style_status_pill(self, label: QLabel, tone: str) -> None:
        if tone == "ok":
            bg, fg, bdr = PALETTE["status_ok_bg"], PALETTE["status_ok"], PALETTE["status_ok_border"]
        elif tone == "warn":
            bg, fg, bdr = PALETTE["status_warn_bg"], PALETTE["status_warn"], PALETTE["status_warn_border"]
        else:
            bg, fg, bdr = PALETTE["input_bg"], PALETTE["text_muted"], PALETTE["border_subtle"]
        label.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {bdr}; "
            f"border-radius: 8px; padding: 6px 10px;"
        )

    def refresh_theme(self) -> None:
        """Refreshes all colors and child components from the active PALETTE."""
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
                border-radius: 10px;
            }}
            """
        )
        self.lbl_warn_icon.setStyleSheet(
            f"font-size: 10.5px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
            f"background-color: {PALETTE['status_warn']}; border-radius: 9px; border: none;"
        )
        warn_text_col = "#FCD34D" if dark else "#92400E"
        self.lbl_warn_text.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
            f"color: {warn_text_col}; background: transparent; border: none;"
        )
        for widget in getattr(self, "_exp_theme_widgets", []):
            widget.refresh_theme()
        self._style_gpu_status_pill()
        if hasattr(self, "lbl_rtmpose_status"):
            self._style_status_pill(self.lbl_rtmpose_status, getattr(self, "_rtmpose_status_tone", "neutral"))
        self._style_phone_telem_status_pill()
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )


__all__ = ["ExperimentalPage"]
