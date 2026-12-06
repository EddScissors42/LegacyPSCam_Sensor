"""
Qt 6 Stylesheet (QSS) Builders for Legacy PSCam Sensor.
Centralizes the Crisp White & PlayStation Blue (#00439C) visual styling
extracted from `ui/gui_qt.py`.
"""
from __future__ import annotations

from ui.theme import PALETTE


def build_main_stylesheet(font_body: str, font_heading: str, arrow_url: str) -> str:
    """Builds the main application QSS stylesheet."""
    return f"""
        QMainWindow, QWidget#centralWidget {{
            background-color: {PALETTE["bg_window"]};
            color: {PALETTE["text_main"]};
            font-family: '{font_body}', 'Segoe UI', sans-serif;
        }}
        QToolTip {{
            background-color: #1D1D1F;
            color: #FFFFFF;
            border: 1px solid #3A3A3C;
            border-radius: 8px;
            padding: 6px 10px;
            font-family: '{font_body}', sans-serif;
            font-size: 11px;
            font-weight: 500;
        }}
        QFrame#sidebar {{
            background-color: {PALETTE["bg_sidebar"]};
            border-right: 1px solid {PALETTE["border_subtle"]};
        }}
        QFrame[class="card"] {{
            background-color: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border_subtle"]};
            border-radius: 14px;
        }}
        QFrame[class="status_balloon"] {{
            background-color: #FFFFFF;
            border: 1px solid {PALETTE["border_subtle"]};
            border-radius: 14px;
        }}
        QFrame[class="spec_badge"] {{
            background-color: {PALETTE["ps_blue_tint"]};
            border: 1px solid #D7E7FF;
            border-radius: 11px;
        }}
        QPushButton[class="btn_cta"] {{
            background-color: {PALETTE["ps_blue"]};
            color: #FFFFFF;
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 14px;
            letter-spacing: 0.4px;
            border-radius: 12px;
            padding: 12px 18px;
            border: none;
        }}
        QPushButton[class="btn_cta"]:hover {{
            background-color: {PALETTE["ps_blue_hover"]};
        }}
        QPushButton[class="btn_cta"]:pressed {{
            background-color: {PALETTE["ps_blue_active"]};
        }}
        QPushButton[class="btn_cta"]:disabled {{
            background-color: #D2D2D7;
            color: #8E8E93;
        }}
        QPushButton[class="btn_secondary"] {{
            background-color: {PALETTE["input_bg"]};
            color: {PALETTE["text_main"]};
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 11px;
            border-radius: 10px;
            padding: 8px 14px;
            border: 1px solid {PALETTE["border_subtle"]};
        }}
        QPushButton[class="btn_secondary"]:hover {{
            background-color: #EAEAF0;
            border-color: {PALETTE["input_border"]};
        }}
        QPushButton[class="btn_secondary"]:pressed {{
            background-color: #DFDFE6;
        }}
        QPushButton[class="btn_secondary"]:disabled {{
            background-color: {PALETTE["input_bg"]};
            color: {PALETTE["text_muted"]};
        }}
        QPushButton[class="btn_update_pill"] {{
            background-color: {PALETTE["ps_blue_tint"]};
            color: {PALETTE["ps_blue"]};
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 10px;
            border: 1px solid #BFDBFE;
            border-radius: 11px;
            padding: 2px 11px;
        }}
        QPushButton[class="btn_update_pill"]:hover {{
            background-color: #DCEBFF;
            border-color: {PALETTE["ps_blue"]};
        }}
        QPushButton[class="btn_update_pill"]:pressed {{
            background-color: #C7E0FF;
        }}
        QPushButton[class="btn_balloon_action"] {{
            background-color: #FFFFFF;
            color: {PALETTE["ps_blue"]};
            font-family: '{font_heading}', sans-serif;
            font-weight: 600;
            font-size: 12px;
            border: 1px solid {PALETTE["border_subtle"]};
            border-radius: 12px;
            padding: 10px 18px;
            text-align: center;
        }}
        QPushButton[class="btn_balloon_action"]:hover {{
            background-color: {PALETTE["ps_blue_tint"]};
            border-color: #BFDBFE;
        }}
        QPushButton[class="btn_balloon_action"]:pressed {{
            background-color: #DCEBFF;
        }}
        QPushButton[class="btn_balloon_action"]:disabled {{
            background-color: {PALETTE["input_bg"]};
            color: {PALETTE["text_muted"]};
            border-color: {PALETTE["border_subtle"]};
        }}
        QComboBox {{
            background-color: {PALETTE["input_bg"]};
            color: {PALETTE["text_main"]};
            font-family: '{font_body}', sans-serif;
            border: 1px solid {PALETTE["input_border"]};
            border-radius: 9px;
            padding: 5px 12px;
            font-size: 12px;
        }}
        QComboBox:hover, QComboBox:on {{
            background-color: #FFFFFF;
            border-color: {PALETTE["ps_blue"]};
        }}
        QComboBox:disabled {{
            border-color: {PALETTE["border_subtle"]};
            color: {PALETTE["text_muted"]};
        }}
        QComboBox::drop-down {{
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 26px;
            border: none;
            background: transparent;
            border-top-right-radius: 8px;
            border-bottom-right-radius: 8px;
        }}
        QComboBox::drop-down:hover {{
            background: transparent;
        }}
        QComboBox::down-arrow {{
            image: url("{arrow_url}");
            width: 9px;
            height: 6px;
        }}
        QComboBox QAbstractItemView {{
            background-color: #FFFFFF;
            color: {PALETTE["text_main"]};
            selection-background-color: {PALETTE["ps_blue"]};
            selection-color: #FFFFFF;
            border: 1px solid {PALETTE["input_border"]};
            border-radius: 10px;
            padding: 4px;
            outline: none;
        }}
        QLineEdit {{
            background-color: {PALETTE["input_bg"]};
            color: {PALETTE["text_main"]};
            font-family: '{font_body}', sans-serif;
            border: 1px solid {PALETTE["input_border"]};
            border-radius: 9px;
            padding: 6px 11px;
            font-size: 12px;
        }}
        QLineEdit:focus {{
            border: 1px solid {PALETTE["ps_blue"]};
            background-color: #FFFFFF;
        }}
        QCheckBox {{
            color: {PALETTE["text_main"]};
            font-family: '{font_body}', sans-serif;
            font-size: 12px;
            spacing: 8px;
            background: transparent;
        }}
        QCheckBox::indicator {{
            width: 17px;
            height: 17px;
            border-radius: 5px;
            border: 1px solid {PALETTE["input_border"]};
            background-color: #FFFFFF;
        }}
        QCheckBox::indicator:hover {{
            border-color: {PALETTE["ps_blue"]};
        }}
        QCheckBox::indicator:checked {{
            background-color: {PALETTE["ps_blue"]};
            border-color: {PALETTE["ps_blue"]};
        }}
        QSlider::groove:horizontal {{
            height: 4px;
            background: #E5E5EA;
            border-radius: 2px;
        }}
        QSlider::sub-page:horizontal {{
            background: {PALETTE["ps_blue"]};
            border-radius: 2px;
        }}
        QSlider::handle:horizontal {{
            background: #FFFFFF;
            border: 2px solid {PALETTE["ps_blue"]};
            width: 14px;
            height: 14px;
            margin-top: -7px;
            margin-bottom: -7px;
            border-radius: 9px;
        }}
        QScrollArea {{
            background: transparent;
            border: none;
        }}
        QScrollBar:vertical {{
            border: none;
            background: transparent;
            width: 6px;
            margin: 2px 0px;
        }}
        QScrollBar::handle:vertical {{
            background: #D1D1D6;
            min-height: 28px;
            border-radius: 3px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: #AEAEB2;
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px;
            background: none;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
            background: none;
        }}
    """


__all__ = ["build_main_stylesheet"]
