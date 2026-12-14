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
    QProgressBar,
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
        pscam_reworked_enabled: bool = False,
        on_dark_mode_toggled: Optional[Callable[[bool], None]] = None,
        on_gpu_accel_toggled: Optional[Callable[[bool], None]] = None,
        on_pscam_reworked_toggled: Optional[Callable[[bool], None]] = None,
        on_remove_pscam_reworked_models: Optional[Callable[[], None]] = None,
        on_back: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_dark_mode_toggled = on_dark_mode_toggled
        self._on_gpu_accel_toggled = on_gpu_accel_toggled
        self._on_pscam_reworked_toggled = on_pscam_reworked_toggled
        self._on_remove_pscam_reworked_models = on_remove_pscam_reworked_models
        self._on_back = on_back
        self._gpu_status_tone: str = "neutral"
        self._pscam_reworked_status_tone: str = "neutral"
        self._pscam_reworked_model_state: str = "not_downloaded"
        self._exp_theme_widgets = []

        self.setObjectName("experimentalPage")
        self._build_ui(
            dark_mode_enabled=bool(dark_mode_enabled),
            gpu_accel_enabled=bool(gpu_accel_enabled),
            pscam_reworked_enabled=bool(pscam_reworked_enabled),
        )
        self.refresh_theme()

    def _build_ui(
        self,
        dark_mode_enabled: bool = False,
        gpu_accel_enabled: bool = False,
        pscam_reworked_enabled: bool = False,
    ) -> None:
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
        gpu_status_lay.setContentsMargins(16, 2, 16, 10)
        self.lbl_gpu_status = QLabel("Detecting GPU hardware...", gpu_status_wrap)
        self.lbl_gpu_status.setWordWrap(True)
        gpu_status_lay.addWidget(self.lbl_gpu_status, stretch=1)
        perf_layout.addWidget(gpu_status_wrap)

        # Hairline divider separating GPU Assist from PlayStation Camera — Reworked
        div_reworked_wrap = QHBoxLayout()
        div_reworked_wrap.setContentsMargins(16, 0, 16, 0)
        self.perf_reworked_divider = QFrame(self.perf_card)
        self.perf_reworked_divider.setFixedHeight(1)
        div_reworked_wrap.addWidget(self.perf_reworked_divider)
        perf_layout.addLayout(div_reworked_wrap)

        # Row 2 — PlayStation Camera — Reworked (GPU DirectML / OpenCL + RTMPose + Stereo Boost)
        row_pscam_reworked = SettingRow(
            "PlayStation Camera — Reworked",
            "Runs a new GPU pose model (DirectML / OpenCL) with enhanced stereo tracking — PlayStation Camera only",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.perf_card,
        )
        self.chk_pscam_reworked = ToggleSwitch("", row_pscam_reworked)
        self.chk_pscam_reworked.setChecked(pscam_reworked_enabled)
        self.chk_pscam_reworked.toggled.connect(self._handle_pscam_reworked_toggled)
        row_pscam_reworked.control_layout.addWidget(self.chk_pscam_reworked)
        self.pscam_reworked_block = row_pscam_reworked
        self._exp_theme_widgets.extend([row_pscam_reworked, self.chk_pscam_reworked])
        perf_layout.addWidget(row_pscam_reworked)

        reworked_status_wrap = QWidget(self.perf_card)
        reworked_status_lay = QVBoxLayout(reworked_status_wrap)
        reworked_status_lay.setContentsMargins(16, 2, 16, 0)
        reworked_status_lay.setSpacing(8)

        self.lbl_pscam_reworked_status = QLabel("Checking GPU backend...", reworked_status_wrap)
        self.lbl_pscam_reworked_status.setWordWrap(True)
        reworked_status_lay.addWidget(self.lbl_pscam_reworked_status)

        # Model Download Notice, Progress Bar & Remove Control (below GPU status pill)
        self.pscam_reworked_model_box = QFrame(reworked_status_wrap)
        self.pscam_reworked_model_box.setObjectName("pscamReworkedModelBox")
        mdl_lay = QVBoxLayout(self.pscam_reworked_model_box)
        mdl_lay.setContentsMargins(12, 9, 12, 9)
        mdl_lay.setSpacing(7)

        mdl_top_row = QHBoxLayout()
        mdl_top_row.setContentsMargins(0, 0, 0, 0)
        mdl_top_row.setSpacing(10)

        self.lbl_pscam_reworked_model_info = QLabel(
            "Activating this option automatically downloads the GPU pose models (~47 MB).",
            self.pscam_reworked_model_box,
        )
        self.lbl_pscam_reworked_model_info.setWordWrap(True)
        mdl_top_row.addWidget(self.lbl_pscam_reworked_model_info, stretch=1)

        self.btn_remove_pscam_reworked_model = QPushButton("Remove", self.pscam_reworked_model_box)
        self.btn_remove_pscam_reworked_model.setProperty("class", "btn_secondary")
        self.btn_remove_pscam_reworked_model.setFixedHeight(28)
        self.btn_remove_pscam_reworked_model.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_remove_pscam_reworked_model.setToolTip("Delete downloaded PlayStation Camera — Reworked ONNX models")
        self.btn_remove_pscam_reworked_model.clicked.connect(self._handle_remove_pscam_reworked_models)
        self.btn_remove_pscam_reworked_model.setVisible(False)
        mdl_top_row.addWidget(self.btn_remove_pscam_reworked_model, alignment=Qt.AlignmentFlag.AlignVCenter)
        mdl_lay.addLayout(mdl_top_row)

        self.pscam_reworked_progress_wrap = QWidget(self.pscam_reworked_model_box)
        prog_lay = QVBoxLayout(self.pscam_reworked_progress_wrap)
        prog_lay.setContentsMargins(0, 0, 0, 0)
        prog_lay.setSpacing(4)

        self.pscam_reworked_progress_bar = QProgressBar(self.pscam_reworked_progress_wrap)
        self.pscam_reworked_progress_bar.setRange(0, 100)
        self.pscam_reworked_progress_bar.setValue(0)
        self.pscam_reworked_progress_bar.setTextVisible(False)
        self.pscam_reworked_progress_bar.setFixedHeight(6)
        prog_lay.addWidget(self.pscam_reworked_progress_bar)

        prog_meta = QHBoxLayout()
        prog_meta.setContentsMargins(0, 0, 0, 0)
        prog_meta.setSpacing(8)
        self.lbl_pscam_reworked_dl_step = QLabel("Downloading models...", self.pscam_reworked_progress_wrap)
        self.lbl_pscam_reworked_dl_pct = QLabel("0%", self.pscam_reworked_progress_wrap)
        self.lbl_pscam_reworked_dl_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        prog_meta.addWidget(self.lbl_pscam_reworked_dl_step, stretch=1)
        prog_meta.addWidget(self.lbl_pscam_reworked_dl_pct)
        prog_lay.addLayout(prog_meta)

        self.pscam_reworked_progress_wrap.setVisible(False)
        mdl_lay.addWidget(self.pscam_reworked_progress_wrap)

        reworked_status_lay.addWidget(self.pscam_reworked_model_box)
        perf_layout.addWidget(reworked_status_wrap)

        col.addWidget(self.perf_card)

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
        footer.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        footer.addStretch()
        outer.addLayout(footer)

    def _handle_dark_mode_toggled(self, checked: bool) -> None:
        if self._on_dark_mode_toggled is not None:
            self._on_dark_mode_toggled(bool(checked))

    def _handle_gpu_accel_toggled(self, checked: bool) -> None:
        if self._on_gpu_accel_toggled is not None:
            self._on_gpu_accel_toggled(bool(checked))

    def _handle_pscam_reworked_toggled(self, checked: bool) -> None:
        if self._on_pscam_reworked_toggled is not None:
            self._on_pscam_reworked_toggled(bool(checked))

    def _handle_remove_pscam_reworked_models(self) -> None:
        if self._on_remove_pscam_reworked_models is not None:
            self._on_remove_pscam_reworked_models()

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

    def set_pscam_reworked_checked(self, checked: bool) -> None:
        """Synchronizes PlayStation Camera — Reworked toggle without re-emitting callback."""
        prev = self.chk_pscam_reworked.blockSignals(True)
        self.chk_pscam_reworked.setChecked(bool(checked))
        self.chk_pscam_reworked.blockSignals(prev)

    def set_gpu_status(self, tone: str, text: str) -> None:
        """Updates the live GPU hardware & backend status pill inside the GPU Assist card."""
        self._gpu_status_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        self.lbl_gpu_status.setText(str(text))
        self._style_status_pill(self.lbl_gpu_status, self._gpu_status_tone)

    def set_pscam_reworked_status(self, tone: str, text: str) -> None:
        """Updates the live PlayStation Camera — Reworked status pill."""
        self._pscam_reworked_status_tone = tone if tone in ("ok", "warn", "neutral") else "neutral"
        self.lbl_pscam_reworked_status.setText(str(text))
        self._style_status_pill(self.lbl_pscam_reworked_status, self._pscam_reworked_status_tone)

    def set_pscam_reworked_model_state(
        self,
        state: str,
        text: str,
        progress_pct: int = 0,
        step_text: str = "",
    ) -> None:
        """
        Updates the model download notice, progress bar, and Remove button:
          - 'not_downloaded': shows notice only
          - 'downloading': shows progress bar + step text + %
          - 'installed': shows installed size + 'Remove' button
          - 'error': shows warning notice
        """
        self._pscam_reworked_model_state = str(state or "not_downloaded")
        self.lbl_pscam_reworked_model_info.setText(str(text))
        is_dl = self._pscam_reworked_model_state == "downloading"
        is_installed = self._pscam_reworked_model_state == "installed"
        self.pscam_reworked_progress_wrap.setVisible(is_dl)
        self.btn_remove_pscam_reworked_model.setVisible(is_installed)
        if is_dl:
            pct = max(0, min(100, int(progress_pct)))
            self.pscam_reworked_progress_bar.setValue(pct)
            self.lbl_pscam_reworked_dl_pct.setText(f"{pct}%")
            if step_text:
                self.lbl_pscam_reworked_dl_step.setText(str(step_text))
        self._style_reworked_model_box()

    def _style_reworked_model_box(self) -> None:
        if not hasattr(self, "pscam_reworked_model_box"):
            return
        state = getattr(self, "_pscam_reworked_model_state", "not_downloaded")
        if state == "error":
            bg, bdr, fg = PALETTE["status_warn_bg"], PALETTE["status_warn_border"], PALETTE["status_warn"]
        else:
            bg, bdr, fg = PALETTE["bg_card_subtle"], PALETTE["border_subtle"], PALETTE["text_muted"]
        self.pscam_reworked_model_box.setStyleSheet(f"""
            QFrame#pscamReworkedModelBox {{
                background-color: {bg};
                border: 1px solid {bdr};
                border-radius: 9px;
            }}
        """)
        self.lbl_pscam_reworked_model_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; color: {fg}; background: transparent; border: none;"
        )
        pct = self.pscam_reworked_progress_bar.value() if hasattr(self, "pscam_reworked_progress_bar") else 0
        bar_col = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
        self.pscam_reworked_progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {PALETTE["border_subtle"]};
                border: none;
                border-radius: 3px;
            }}
            QProgressBar::chunk {{
                background-color: {bar_col};
                border-radius: 3px;
            }}
        """)
        self.lbl_pscam_reworked_dl_step.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_pscam_reworked_dl_pct.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10.5px; font-weight: 700; color: {bar_col}; background: transparent; border: none;"
        )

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

    def _style_gpu_status_pill(self) -> None:
        self._style_status_pill(self.lbl_gpu_status, getattr(self, "_gpu_status_tone", "neutral"))
        if hasattr(self, "lbl_pscam_reworked_status"):
            self._style_status_pill(
                self.lbl_pscam_reworked_status,
                getattr(self, "_pscam_reworked_status_tone", "neutral"),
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
        if hasattr(self, "perf_reworked_divider"):
            self.perf_reworked_divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")
        self._style_gpu_status_pill()
        self._style_reworked_model_box()
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )


__all__ = ["ExperimentalPage"]
