"""
Declarative Qt 6 Calibration Page Builder: Play Space Calibration & Room Score.
Presents the active camera's saved room calibration in friendly, non-technical language
with a 0-100 Room Score, visual score bar, 4 plain-language metric chips, and controls
to launch or reset the 4-step Play Space Calibration wizard.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import CardSectionHeader


class UICalibrationPageMixin:
    """Declarative builder for the dedicated Calibration tab (stacked_view index 4)."""

    def _build_room_calib_view(self):
        """Constructs the Calibration tab with Play Space Score (0-100) and wizard launcher."""
        self.page_room_calib = QWidget()
        layout = QVBoxLayout(self.page_room_calib)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        self._calib_tab_theme_widgets = []

        # --- Card 1: Play Space Calibration & Room Score ---
        self.room_calib_card = QFrame(self.page_room_calib)
        self.room_calib_card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.room_calib_card)
        card_lay.setContentsMargins(0, 0, 0, 16)
        card_lay.setSpacing(0)

        hdr = CardSectionHeader(
            "Play Space Calibration",
            "Quick 4-step room check to measure your dance area and camera setup",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.room_calib_card,
        )
        self.lbl_play_space_sub = hdr.lbl_subtitle
        self._calib_tab_theme_widgets.append(hdr)
        card_lay.addWidget(hdr)

        body = QWidget(self.room_calib_card)
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(16, 14, 16, 0)
        body_lay.setSpacing(12)

        # Hero Score Box (0-100 Room Score + Rating Badge + Progress Bar)
        self.room_score_box = QFrame(body)
        self.room_score_box.setObjectName("roomScoreBox")
        sb_lay = QVBoxLayout(self.room_score_box)
        sb_lay.setContentsMargins(16, 14, 16, 14)
        sb_lay.setSpacing(8)

        score_top = QHBoxLayout()
        score_top.setSpacing(10)

        score_left = QVBoxLayout()
        score_left.setSpacing(2)
        self.lbl_room_score_eyebrow = QLabel("PLAY SPACE SCORE", self.room_score_box)
        self.lbl_room_score_value = QLabel("-- / 100", self.room_score_box)
        score_left.addWidget(self.lbl_room_score_eyebrow)
        score_left.addWidget(self.lbl_room_score_value)
        score_top.addLayout(score_left)
        score_top.addStretch()

        self.lbl_room_score_badge = QLabel("Not calibrated", self.room_score_box)
        self.lbl_room_score_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_room_score_badge.setFixedHeight(28)
        score_top.addWidget(self.lbl_room_score_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        sb_lay.addLayout(score_top)

        self.bar_room_score = QProgressBar(self.room_score_box)
        self.bar_room_score.setRange(0, 100)
        self.bar_room_score.setValue(0)
        self.bar_room_score.setTextVisible(False)
        self.bar_room_score.setFixedHeight(9)
        sb_lay.addWidget(self.bar_room_score)

        self.lbl_room_score_headline = QLabel(
            "Run the guided calibration to measure your room and get your score.",
            self.room_score_box,
        )
        self.lbl_room_score_headline.setWordWrap(True)
        sb_lay.addWidget(self.lbl_room_score_headline)

        body_lay.addWidget(self.room_score_box)

        # 4 Friendly Metric Chips (shown once calibrated)
        self.room_metrics_host = QWidget(body)
        metrics_grid = QGridLayout(self.room_metrics_host)
        metrics_grid.setContentsMargins(0, 0, 0, 0)
        metrics_grid.setSpacing(10)

        self.calib_chip_dist, self.lbl_calib_dist_val = self._make_calib_metric_chip(
            self.room_metrics_host, "Distance", "--"
        )
        self.calib_chip_space, self.lbl_calib_space_val = self._make_calib_metric_chip(
            self.room_metrics_host, "Play Area", "--"
        )
        self.calib_chip_cam, self.lbl_calib_cam_val = self._make_calib_metric_chip(
            self.room_metrics_host, "Camera Angle", "--"
        )
        self.calib_chip_light, self.lbl_calib_light_val = self._make_calib_metric_chip(
            self.room_metrics_host, "Lighting", "--"
        )
        metrics_grid.addWidget(self.calib_chip_dist, 0, 0)
        metrics_grid.addWidget(self.calib_chip_space, 0, 1)
        metrics_grid.addWidget(self.calib_chip_cam, 1, 0)
        metrics_grid.addWidget(self.calib_chip_light, 1, 1)
        self.room_metrics_host.setVisible(False)
        body_lay.addWidget(self.room_metrics_host)

        # Plain-language tip / recommendation line
        self.lbl_room_calib_tip = QLabel("", body)
        self.lbl_room_calib_tip.setWordWrap(True)
        self.lbl_room_calib_tip.setVisible(False)
        body_lay.addWidget(self.lbl_room_calib_tip)

        # Primary Action Buttons Row
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 4, 0, 0)
        btn_row.setSpacing(10)

        self.btn_calibrate_room = QPushButton("CALIBRATE PLAY SPACE", body)
        self.btn_calibrate_room.setProperty("class", "btn_cta")
        self.btn_calibrate_room.setFixedHeight(42)
        self.btn_calibrate_room.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_calibrate_room.setToolTip("Open the interactive 4-step Play Space Calibration guide")
        self.btn_calibrate_room.clicked.connect(self._open_play_space_wizard)
        btn_row.addWidget(self.btn_calibrate_room, stretch=1)

        self.btn_reset_room_calib = QPushButton("Reset", body)
        self.btn_reset_room_calib.setProperty("class", "btn_secondary")
        self.btn_reset_room_calib.setFixedHeight(42)
        self.btn_reset_room_calib.setMinimumWidth(92)
        self.btn_reset_room_calib.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_room_calib.setToolTip("Clear saved play space measurements for this camera")
        self.btn_reset_room_calib.clicked.connect(self._reset_play_space_calibration)
        self.btn_reset_room_calib.setVisible(False)
        btn_row.addWidget(self.btn_reset_room_calib)

        body_lay.addLayout(btn_row)
        card_lay.addWidget(body)

        layout.addWidget(self.room_calib_card)
        layout.addStretch()

        self.scroll_room_calib = self._create_scroll_page(self.page_room_calib)
        self.stacked_view.addWidget(self.scroll_room_calib)
        self._refresh_calibration_page_theme()

    def _make_calib_metric_chip(self, parent: QWidget, title: str, initial: str):
        box = QFrame(parent)
        box.setObjectName("calibMetricChip")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(13, 10, 13, 10)
        lay.setSpacing(3)
        lbl_t = QLabel(title.upper(), box)
        lbl_t.setObjectName("calibChipTitle")
        lbl_v = QLabel(initial, box)
        lbl_v.setObjectName("calibChipVal")
        lbl_v.setWordWrap(True)
        lay.addWidget(lbl_t)
        lay.addWidget(lbl_v)
        return box, lbl_v

    def _refresh_calibration_page_theme(self) -> None:
        """Refreshes inline Light/Dark Mode styles on the Calibration tab."""
        dark = is_dark_mode()
        for w in getattr(self, "_calib_tab_theme_widgets", []):
            w.refresh_theme()

        if hasattr(self, "page_room_calib"):
            self.page_room_calib.setStyleSheet(f"""
                QFrame#roomScoreBox {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 12px;
                }}
                QFrame#calibMetricChip {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 10px;
                }}
                QLabel#calibChipTitle {{
                    font-family: '{self.font_heading}';
                    font-size: 9.5px;
                    font-weight: 700;
                    letter-spacing: 0.7px;
                    color: {PALETTE["text_dim"]};
                    background: transparent;
                    border: none;
                }}
                QLabel#calibChipVal {{
                    font-family: '{self.font_body}';
                    font-size: 12px;
                    font-weight: 600;
                    color: {PALETTE["text_main"]};
                    background: transparent;
                    border: none;
                }}
            """)

        if hasattr(self, "lbl_room_score_eyebrow"):
            self.lbl_room_score_eyebrow.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 700; "
                f"letter-spacing: 0.9px; color: {PALETTE['text_dim']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_room_score_value"):
            self.lbl_room_score_value.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 26px; font-weight: 700; "
                f"color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_room_score_headline"):
            self.lbl_room_score_headline.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11.5px; color: {PALETTE['text_muted']}; "
                "background: transparent; border: none;"
            )
        if hasattr(self, "lbl_room_calib_tip"):
            self.lbl_room_calib_tip.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
                f"color: {'#93C5FD' if dark else PALETTE['blue_dark']}; background: transparent; border: none;"
            )
        if hasattr(self, "bar_room_score"):
            self.bar_room_score.setStyleSheet(f"""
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
        self._style_room_score_badge()

    def _style_room_score_badge(self, rating: str = "") -> None:
        if not hasattr(self, "lbl_room_score_badge"):
            return
        r = str(rating or "").strip().lower()
        if r == "excellent":
            bg, fg, bd = PALETTE["status_ok_bg"], PALETTE["status_ok"], PALETTE["status_ok_border"]
        elif r == "good":
            bg, fg, bd = PALETTE["ps_blue_tint"], PALETTE["ps_blue"], PALETTE["ps_blue_border"]
        elif r in ("fair", "needs adjustment"):
            bg, fg, bd = PALETTE["status_warn_bg"], PALETTE["status_warn"], PALETTE["status_warn_border"]
        else:
            bg, fg, bd = PALETTE["bg_card"], PALETTE["text_muted"], PALETTE["border_subtle"]
        self.lbl_room_score_badge.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 700; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {bd}; "
            "border-radius: 14px; padding: 0px 12px;"
        )


__all__ = ["UICalibrationPageMixin"]
