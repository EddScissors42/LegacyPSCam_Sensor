"""
Credits & Information Full-Window View — Legacy PSCam Sensor (Qt 6).
Apple-inspired clean layout embedded directly inside the main window's root stack,
with simplified descriptions, live runtime library versions, Skalitz Tracking Engine
version, developer/inspiration credits, unofficial disclaimer, and a bottom-right '<' back button.
"""

from __future__ import annotations

import platform
from importlib import metadata as importlib_metadata
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QIcon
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
from ui.icons import generate_kofi_icon_pil
from ui.theme import PALETTE, is_dark_mode
from ui.widgets import pil_to_qpixmap

KOFI_URL = "https://ko-fi.com/edd42"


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


class CreditsInfoPage(QWidget):
    """Full-window Apple-inspired Credits & Information page embedded in the main window."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_back: Optional[Callable[[], None]] = None,
        on_check_updates: Optional[Callable[[], None]] = None,
        embedded: bool = False,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_back = on_back
        self._on_check_updates = on_check_updates
        self._embedded = bool(embedded)
        self.info = collect_runtime_info()

        self.setObjectName("creditsPage")
        self._lib_chips: List[Tuple[QLabel, str, str]] = []
        self._build_ui()
        self.refresh_theme()

    def refresh_theme(self) -> None:
        """Updates all stylesheet tokens and inline labels to match Light or Dark Mode."""
        dark = is_dark_mode()
        self.setStyleSheet(
            f"""
            QWidget#creditsPage {{
                background-color: {PALETTE['bg_window']};
                color: {PALETTE['text_main']};
                font-family: '{self.font_body}';
            }}
            QScrollArea#creditsScroll {{
                background: transparent;
                border: none;
            }}
            QFrame#creditsCard {{
                background-color: {PALETTE['bg_card']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 16px;
            }}
            QFrame#disclaimerCard {{
                background-color: {PALETTE['status_warn_bg']};
                border: 1px solid {PALETTE['status_warn_border']};
                border-radius: 14px;
            }}
            QLabel#kicker {{
                font-family: '{self.font_heading}';
                color: {PALETTE['text_muted']};
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.9px;
                background: transparent;
            }}
            QLabel#appBadge {{
                font-family: '{self.font_heading}';
                background-color: {PALETTE['ps_blue_tint']};
                color: {PALETTE['ps_blue']};
                border: 1px solid {PALETTE['ps_blue_border']};
                border-radius: 10px;
                padding: 3px 11px;
                font-size: 11px;
                font-weight: 700;
            }}
            QLabel#enginePill {{
                font-family: '{self.font_heading}';
                background-color: {PALETTE['status_ok_bg']};
                color: {PALETTE['status_ok']};
                border: 1px solid {PALETTE['status_ok_border']};
                border-radius: 9px;
                padding: 2px 9px;
                font-size: 11px;
                font-weight: 700;
            }}
            QLabel#libPill {{
                font-family: '{self.font_body}';
                background-color: {PALETTE['bg_window']};
                color: {PALETTE['text_main']};
                border: 1px solid {PALETTE['border_subtle']};
                border-radius: 10px;
                padding: 8px 12px;
                font-size: 12px;
            }}
            """
        )
        self.lbl_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent;"
        )
        self.lbl_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; color: {PALETTE['text_muted']}; font-size: 13px; background: transparent;"
        )
        self.lbl_dh.setStyleSheet(
            f"font-family: '{self.font_heading}'; color: {'#FBBF24' if dark else '#B45309'}; font-size: 11px; font-weight: 800; letter-spacing: 0.8px; background: transparent;"
        )
        self.lbl_disc.setStyleSheet(
            f"font-family: '{self.font_body}'; color: {'#FDE68A' if dark else '#78350F'}; font-size: 12px; background: transparent;"
        )
        self.lbl_cred.setStyleSheet(
            f"font-family: '{self.font_body}'; color: {PALETTE['text_main']}; font-size: 13px; background: transparent;"
        )
        if hasattr(self, "lbl_support_desc"):
            self.lbl_support_desc.setStyleSheet(
                f"font-family: '{self.font_body}'; color: {PALETTE['text_muted']}; font-size: 12px; background: transparent;"
            )
        if hasattr(self, "btn_kofi_about"):
            kofi_pil = generate_kofi_icon_pil(size=(18, 15), scale=4, dark_mode=dark)
            self.btn_kofi_about.setIcon(QIcon(pil_to_qpixmap(kofi_pil, 4.0)))
            self.btn_kofi_about.setStyleSheet(
                f"QPushButton {{ font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; "
                f"background-color: {PALETTE['bg_window']}; color: {PALETTE['text_main']}; "
                f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 10px; padding: 6px 14px; }}"
                f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; "
                f"border-color: {PALETTE['ps_blue']}; }}"
            )
        self.lbl_eng.setStyleSheet(
            f"font-family: '{self.font_body}'; color: {PALETTE['text_main']}; font-size: 12.5px; background: transparent;"
        )
        self.lbl_tools.setStyleSheet(
            f"font-family: '{self.font_body}'; color: {PALETTE['text_main']}; font-size: 12.5px; background: transparent;"
        )
        for chip, name, ver in self._lib_chips:
            chip.setText(
                f"<span style=\"font-family:'{self.font_heading}'; font-weight:700;\">{name}</span><br>"
                f"<span style=\"font-family:'{self.font_body}'; color:{PALETTE['text_muted']};\">{ver}</span>"
            )
        self.btn_back.setStyleSheet(
            f"QPushButton {{ font-family: '{self.font_heading}'; background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700; }}"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )
        if hasattr(self, "btn_check_updates"):
            self.btn_check_updates.setStyleSheet(
                f"QPushButton {{ font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; "
                f"background-color: {PALETTE['bg_sidebar_btn']}; color: {PALETTE['text_main']}; "
                f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 10px; padding: 4px 12px; }}"
                f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
                f"QPushButton:disabled {{ color: {PALETTE['text_dim']}; }}"
            )

    def set_update_check_status(self, text: str, enabled: bool = True) -> None:
        if hasattr(self, "btn_check_updates"):
            self.btn_check_updates.setText(str(text))
            self.btn_check_updates.setEnabled(bool(enabled))

    def _make_card(self, object_name: str = "creditsCard") -> Tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName(object_name)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)
        return card, lay

    def _add_kicker(self, layout: QVBoxLayout, text: str) -> None:
        lbl = QLabel(text.upper())
        lbl.setObjectName("kicker")
        lbl.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        layout.addWidget(lbl)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        if self._embedded:
            outer.setContentsMargins(0, 4, 0, 0)
            outer.setSpacing(0)
        else:
            outer.setContentsMargins(28, 22, 28, 18)
            outer.setSpacing(12)

        # Scrollable centered content column (Apple-clean breathing room)
        scroll = QScrollArea(self)
        scroll.setObjectName("creditsScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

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
        hero_row = QHBoxLayout()
        hero_row.setSpacing(12)
        hero_text = QVBoxLayout()
        hero_text.setSpacing(3)

        self.lbl_title = QLabel(self.info["app_name"])
        hero_text.addWidget(self.lbl_title)

        self.lbl_sub = QLabel("now imagine that there’s a lovely description here")
        hero_text.addWidget(self.lbl_sub)
        hero_row.addLayout(hero_text, 1)

        badge_col = QVBoxLayout()
        badge_col.setSpacing(6)
        badge_col.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

        lbl_badge = QLabel(self.info["app_version"])
        lbl_badge.setObjectName("appBadge")
        badge_col.addWidget(lbl_badge, 0, Qt.AlignmentFlag.AlignRight)

        self.btn_check_updates = QPushButton("Check for Updates", col_widget)
        self.btn_check_updates.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_check_updates.setFixedHeight(26)
        if self._on_check_updates is not None:
            self.btn_check_updates.clicked.connect(self._on_check_updates)
        else:
            self.btn_check_updates.setVisible(False)
        badge_col.addWidget(self.btn_check_updates, 0, Qt.AlignmentFlag.AlignRight)

        hero_row.addLayout(badge_col)
        col.addLayout(hero_row)

        # Card 1 — Unofficial Disclaimer (top, right above Credits)
        c_disc, l_disc = self._make_card("disclaimerCard")
        self.lbl_dh = QLabel("UNOFFICIAL PROJECT")
        self.lbl_dh.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        l_disc.addWidget(self.lbl_dh)

        self.lbl_disc = QLabel(
            "Legacy PSCam Sensor is an independent, fan-made open-source project. "
            "It is <b>not official</b> and has no involvement, endorsement, or affiliation with the "
            "Legacy team, Ubisoft or Just Dance Game team. "
            "All credits belong to their respective owners."
        )
        self.lbl_disc.setWordWrap(True)
        self.lbl_disc.setTextFormat(Qt.TextFormat.RichText)
        l_disc.addWidget(self.lbl_disc)
        col.addWidget(c_disc)

        # Card 2 — Credits & Support
        c_cred, l_cred = self._make_card()
        self._add_kicker(l_cred, "Credits")
        self.lbl_cred = QLabel(
            "<b>Created by</b> Edd<br>"
            "<b>License</b> MIT Open Source<br><br>"
            "Inspired by Legacy Sensor from itsVexor<br>"
            "Skalitz is a reference from the game Kingdom Come: Deliverance "
            "developed by Warhorse Studios and published by Deep Silver<br>"
            "Icons from flaticon.com"
        )
        self.lbl_cred.setWordWrap(True)
        self.lbl_cred.setTextFormat(Qt.TextFormat.RichText)
        l_cred.addWidget(self.lbl_cred)
        col.addWidget(c_cred)

        # Card 2.5 — Support the Project (Ko-fi)
        c_sup, l_sup = self._make_card()
        self._add_kicker(l_sup, "Support the Project")
        self.lbl_support_desc = QLabel(
            "LPSCam will always be free. I'd really appreciate it if, "
            "you could support its ongoing development:"
        )
        self.lbl_support_desc.setWordWrap(True)
        l_sup.addWidget(self.lbl_support_desc)

        sup_row = QHBoxLayout()
        sup_row.setContentsMargins(0, 2, 0, 0)
        sup_row.setSpacing(8)
        self.btn_kofi_about = QPushButton(" Buy me a coffee!", c_sup)
        self.btn_kofi_about.setFixedHeight(34)
        self.btn_kofi_about.setIconSize(QSize(18, 15))
        self.btn_kofi_about.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_kofi_about.setToolTip(KOFI_URL)
        self.btn_kofi_about.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(KOFI_URL)))
        sup_row.addWidget(self.btn_kofi_about)
        sup_row.addStretch()
        l_sup.addLayout(sup_row)
        col.addWidget(c_sup)

        # Card 3 — Motion & AI Engine (clean Apple-style summary)
        c_eng, l_eng = self._make_card()
        eng_hdr = QHBoxLayout()
        eng_hdr.setSpacing(8)
        lbl_ek = QLabel("MOTION & AI")
        lbl_ek.setObjectName("kicker")
        lbl_ek.setFont(QFont(self.font_heading, 9, QFont.Weight.Bold))
        eng_hdr.addWidget(lbl_ek)
        eng_hdr.addStretch()
        lbl_ep = QLabel(f"{self.info['engine_name']} {self.info['engine_version']}")
        lbl_ep.setObjectName("enginePill")
        eng_hdr.addWidget(lbl_ep)
        l_eng.addLayout(eng_hdr)

        self.lbl_eng = QLabel(
            f"<b>{self.info['engine_name']}</b> — Custom 60 FPS tracking engine built for "
            f"smooth movement, natural hand response, PlayStation 4 Camera depth, and automatic room calibration.<br><br>"
            f"<b>MediaPipe Pose ({self.info['mediapipe']})</b> — Google's BlazePose 3D body tracking running "
            f"locally on your PC with a bundled offline Full AI model."
        )
        self.lbl_eng.setWordWrap(True)
        self.lbl_eng.setTextFormat(Qt.TextFormat.RichText)
        l_eng.addWidget(self.lbl_eng)
        col.addWidget(c_eng)

        # Card 4 — Other Tools (Zero-File Game Bridge)
        c_tools, l_tools = self._make_card()
        self._add_kicker(l_tools, "Other Tools")
        self.lbl_tools = QLabel(
            "<b>Zero-File Game Bridge</b> — Connects directly to Legacy in memory "
            "(Kinect &amp; PlayStation Move) without replacing any files in your game folder."
        )
        self.lbl_tools.setWordWrap(True)
        self.lbl_tools.setTextFormat(Qt.TextFormat.RichText)
        l_tools.addWidget(self.lbl_tools)
        col.addWidget(c_tools)

        # Card 5 — Core Libraries (3x2 airy chips)
        c_libs, l_libs = self._make_card()
        self._add_kicker(l_libs, "Built With")
        grid = QGridLayout()
        grid.setSpacing(8)
        lib_rows: List[Tuple[str, str]] = [
            ("Python", self.info["python"]),
            ("MediaPipe", self.info["mediapipe"]),
            ("PySide6", self.info["pyside6"]),
            ("OpenCV", self.info["opencv"]),
            ("NumPy", self.info["numpy"]),
            ("Pillow", self.info["pillow"]),
        ]
        for idx, (name, ver) in enumerate(lib_rows):
            chip = QLabel(f"<b>{name}</b><br><span style='color:{PALETTE['text_muted']};'>{ver}</span>")
            chip.setObjectName("libPill")
            chip.setTextFormat(Qt.TextFormat.RichText)
            self._lib_chips.append((chip, name, ver))
            grid.addWidget(chip, idx // 3, idx % 3)
        l_libs.addLayout(grid)
        col.addWidget(c_libs)

        col.addStretch()
        host_lay.addWidget(col_widget, 10)
        host_lay.addStretch(1)

        scroll.setWidget(scroll_host)
        outer.addWidget(scroll, 1)

        # Bottom-left clean rounded-square '<' Back button (matching Open Logs Folder btn_secondary style)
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


class CreditsInfoDialog(QDialog):
    """Optional standalone dialog wrapper around CreditsInfoPage for backwards compatibility."""

    def __init__(
        self,
        parent: QWidget | None = None,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
    ):
        super().__init__(parent)
        self.setWindowTitle("Credits & Information — Legacy PSCam Sensor")
        self.setModal(True)
        self.resize(620, 620)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.page = CreditsInfoPage(
            self,
            font_title=font_title,
            font_heading=font_heading,
            font_body=font_body,
            on_back=self.accept,
        )
        lay.addWidget(self.page)
