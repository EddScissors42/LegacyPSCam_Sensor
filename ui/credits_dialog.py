"""
Credits & Information Dialog — Legacy PSCam Sensor (Qt 6).
Displays developer credits, inspiration notice, Skalitz Tracking Engine version,
MediaPipe Pose & core library runtime versions, and unofficial community disclaimer.
"""

from __future__ import annotations

import platform
from importlib import metadata as importlib_metadata
from typing import List, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import version
from sensor import ENGINE_NAME, ENGINE_VERSION
from ui.theme import PALETTE


def _safe_pkg_version(pkg_name: str, fallback: str = "N/A") -> str:
    """Reads installed package version cheaply via importlib.metadata without importing heavy modules."""
    try:
        return importlib_metadata.version(pkg_name)
    except Exception:
        return fallback


def collect_runtime_info() -> dict:
    """Collects live runtime versions of the app, engine, MediaPipe Pose, and key libraries."""
    mp_ver = _safe_pkg_version("mediapipe")
    cv_ver = _safe_pkg_version("opencv-python")
    if cv_ver == "N/A":
        cv_ver = _safe_pkg_version("opencv-python-headless")
    np_ver = _safe_pkg_version("numpy")
    qt_ver = _safe_pkg_version("PySide6")
    pil_ver = _safe_pkg_version("pillow")

    return {
        "app_name": version.APP_NAME,
        "app_version": version.VERSION_STRING,
        "engine_name": ENGINE_NAME,
        "engine_version": f"v{ENGINE_VERSION}",
        "python": platform.python_version(),
        "mediapipe": mp_ver,
        "opencv": cv_ver,
        "numpy": np_ver,
        "pyside6": qt_ver,
        "pillow": pil_ver,
    }


class CreditsInfoDialog(QDialog):
    """PlayStation-inspired clean modal dialog showing Credits, Engine/AI Stack & Legal Disclaimer."""

    def __init__(self, parent: QWidget | None = None, font_heading: str = "Segoe UI", font_body: str = "Segoe UI"):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self.info = collect_runtime_info()

        self.setWindowTitle("Credits & Information — Legacy PSCam Sensor")
        self.setModal(True)
        self.setMinimumSize(560, 580)
        self.resize(580, 620)
        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {PALETTE['bg_window']};
                color: {PALETTE['text_main']};
                font-family: '{font_body}';
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QFrame#info_card {{
                background-color: {PALETTE['bg_card']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 12px;
            }}
            QFrame#disclaimer_card {{
                background-color: #FFFBEB;
                border: 1px solid #FDE68A;
                border-radius: 12px;
            }}
            QLabel#section_hdr {{
                color: {PALETTE['ps_blue']};
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 0.8px;
                background: transparent;
            }}
            QLabel#version_badge {{
                background-color: {PALETTE['ps_blue_tint']};
                color: {PALETTE['ps_blue']};
                border: 1px solid #BFDBFE;
                border-radius: 9px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 700;
            }}
            QLabel#engine_badge {{
                background-color: #F0FDF4;
                color: #15803D;
                border: 1px solid #BBF7D0;
                border-radius: 8px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 700;
            }}
            QLabel#lib_chip {{
                background-color: {PALETTE['bg_sidebar']};
                color: {PALETTE['text_main']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 12px;
            }}
            QPushButton#btn_close_credits {{
                background-color: {PALETTE['ps_blue']};
                color: #FFFFFF;
                border: none;
                border-radius: 8px;
                padding: 8px 26px;
                font-size: 13px;
                font-weight: 700;
            }}
            QPushButton#btn_close_credits:hover {{
                background-color: {PALETTE['ps_blue_hover']};
            }}
            """
        )

        self._build_ui()

    def _make_card(self, object_name: str = "info_card") -> Tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName(object_name)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        return card, lay

    def _add_section_header(self, layout: QVBoxLayout, text: str) -> None:
        lbl = QLabel(text.upper())
        lbl.setObjectName("section_hdr")
        lbl.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        layout.addWidget(lbl)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        # Header banner
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(10)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        lbl_title = QLabel(self.info["app_name"])
        lbl_title.setFont(QFont(self.font_heading, 17, QFont.Weight.Bold))
        lbl_title.setStyleSheet(f"color: {PALETTE['text_main']}; background: transparent;")
        title_col.addWidget(lbl_title)

        lbl_sub = QLabel("Low-Latency Motion Sensor for Just Dance PC")
        lbl_sub.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 12px; background: transparent;")
        title_col.addWidget(lbl_sub)
        hdr_row.addLayout(title_col, 1)

        lbl_ver = QLabel(self.info["app_version"])
        lbl_ver.setObjectName("version_badge")
        lbl_ver.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_row.addWidget(lbl_ver, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hdr_row)

        # Scrollable cards area
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        content.setStyleSheet("background: transparent;")
        c_lay = QVBoxLayout(content)
        c_lay.setContentsMargins(0, 2, 4, 2)
        c_lay.setSpacing(12)

        # 1. Credits & Inspiration Card
        card_cred, lay_cred = self._make_card()
        self._add_section_header(lay_cred, "Credits & Inspiration")
        lbl_dev = QLabel(
            f"<b>Developed by:</b> EddScissors42 (Reydner Barros)<br>"
            f"<b>Inspired by:</b> <b>Legacy Sensor</b> by <b>itsVexor</b><br>"
            f"<b>License:</b> Open Source (MIT License)"
        )
        lbl_dev.setWordWrap(True)
        lbl_dev.setTextFormat(Qt.TextFormat.RichText)
        lbl_dev.setStyleSheet(f"color: {PALETTE['text_main']}; font-size: 12.5px; background: transparent;")
        lay_cred.addWidget(lbl_dev)
        c_lay.addWidget(card_cred)

        # 2. Tracking Engine & AI Stack Card
        card_eng, lay_eng = self._make_card()
        eng_hdr = QHBoxLayout()
        eng_hdr.setSpacing(8)
        lbl_eh = QLabel("TRACKING ENGINE & POSE AI")
        lbl_eh.setObjectName("section_hdr")
        lbl_eh.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        eng_hdr.addWidget(lbl_eh)
        eng_hdr.addStretch()
        lbl_eng_badge = QLabel(f"{self.info['engine_name']} {self.info['engine_version']}")
        lbl_eng_badge.setObjectName("engine_badge")
        eng_hdr.addWidget(lbl_eng_badge)
        lay_eng.addLayout(eng_hdr)

        lbl_eng_desc = QLabel(
            f"<b>{self.info['engine_name']} ({self.info['engine_version']}):</b> "
            f"60 FPS kinematic pipeline featuring One-Euro 3D filtering, Arm Surgery (PyrLK + 2-Bone IK), "
            f"SessionBodyCache A-Pose Auto-Lock, Async PS4 Stereo SGBM, Durango 25-Joint JDB2 with real "
            f"palm roll &amp; HandState, Universal Phase-Lead, Anti-Ghost filtering, and Fixed Room Memory.<br><br>"
            f"<b>MediaPipe Pose ({self.info['mediapipe']}):</b> Google MediaPipe Tasks Vision API "
            f"(<code>PoseLandmarker</code> / BlazePose GHUM 3D) running via TensorFlow Lite XNNPACK CPU "
            f"with bundled offline models (<code>Lite</code> 5.5 MB &amp; <code>Full</code> 9.0 MB).<br><br>"
            f"<b>In-Memory Emulation:</b> Unified open-source <code>Legacy20.dll</code> / "
            f"<code>Legacy20_x64.dll</code> (Kinect v2 / Durango COM) and "
            f"<code>LegacyMove.dll</code> / <code>LegacyMove_x64.dll</code> (PlayStation Move ZCM2 HID)."
        )
        lbl_eng_desc.setWordWrap(True)
        lbl_eng_desc.setTextFormat(Qt.TextFormat.RichText)
        lbl_eng_desc.setStyleSheet(f"color: {PALETTE['text_main']}; font-size: 12px; background: transparent;")
        lay_eng.addWidget(lbl_eng_desc)
        c_lay.addWidget(card_eng)

        # 3. Core Libraries Card
        card_libs, lay_libs = self._make_card()
        self._add_section_header(lay_libs, "Core Libraries & Runtime")
        grid = QGridLayout()
        grid.setSpacing(8)
        lib_rows: List[Tuple[str, str]] = [
            ("Python", self.info["python"]),
            ("MediaPipe", self.info["mediapipe"]),
            ("PySide6 (Qt 6)", self.info["pyside6"]),
            ("OpenCV", self.info["opencv"]),
            ("NumPy", self.info["numpy"]),
            ("Pillow", self.info["pillow"]),
        ]
        for idx, (name, ver) in enumerate(lib_rows):
            chip = QLabel(f"<b>{name}</b><br><span style='color:{PALETTE['text_muted']};'>{ver}</span>")
            chip.setObjectName("lib_chip")
            chip.setTextFormat(Qt.TextFormat.RichText)
            grid.addWidget(chip, idx // 2, idx % 2)
        lay_libs.addLayout(grid)
        c_lay.addWidget(card_libs)

        # 4. Unofficial Disclaimer Card
        card_disc, lay_disc = self._make_card("disclaimer_card")
        lbl_dh = QLabel("DISCLAIMER — UNOFFICIAL COMMUNITY PROJECT")
        lbl_dh.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        lbl_dh.setStyleSheet("color: #B45309; font-size: 11px; font-weight: 800; letter-spacing: 0.7px; background: transparent;")
        lay_disc.addWidget(lbl_dh)

        lbl_disc = QLabel(
            "Legacy PSCam Sensor is an independent, fan-made open-source project. "
            "It is <b>NOT an official tool</b> from the Just Dance Legacy / Legacy Lab teams, "
            "and those teams have no involvement, affiliation, or responsibility for this software. "
            "All product names, logos, and trademarks (including Just Dance, PlayStation, DualShock, "
            "and Kinect) belong to their respective owners."
        )
        lbl_disc.setWordWrap(True)
        lbl_disc.setTextFormat(Qt.TextFormat.RichText)
        lbl_disc.setStyleSheet("color: #78350F; font-size: 12px; background: transparent;")
        lay_disc.addWidget(lbl_disc)
        c_lay.addWidget(card_disc)

        c_lay.addStretch()
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        # Footer Close button
        footer = QHBoxLayout()
        footer.addStretch()
        self.btn_close = QPushButton("Close", self)
        self.btn_close.setObjectName("btn_close_credits")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_close)
        root.addLayout(footer)
