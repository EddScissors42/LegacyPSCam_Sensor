"""
Declarative Qt 6 Page 3 Builder: Phone Controller (iPhone / Android Motion via Wi-Fi).
Constructs the caution banner, QR Code pairing card (with IP selector, refresh & firewall button),
Motion Sensitivity setting, Just Dance Motion Link (PS Move ZCM2) live status card, and iOS Safari tip.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFrame
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import SettingBlock


class UIPhoneCtrlPageMixin:
    """Declarative builder for Page 3 (Phone Controller — Wireless iOS/Android Motion)."""

    def _build_phone_ctrl_view(self):
        """Constructs Page 3: Phone Controller (PlayStation Move ZCM2 via Mobile Browser)."""
        self.page_phone_ctrl = QWidget()
        layout = QVBoxLayout(self.page_phone_ctrl)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        pc_card = QFrame(self.page_phone_ctrl)
        pc_card.setProperty("class", "card")
        pc_layout = QVBoxLayout(pc_card)
        pc_layout.setContentsMargins(16, 16, 16, 16)
        pc_layout.setSpacing(12)

        self.lbl_pctrl_title = QLabel("Phone Controller", pc_card)
        pc_layout.addWidget(self.lbl_pctrl_title)

        self.lbl_pctrl_sub = QLabel(
            "Use your iPhone or Android smartphone as a wireless motion controller directly in Safari or Chrome — no app install or iOS sideloading required.",
            pc_card,
        )
        self.lbl_pctrl_sub.setWordWrap(True)
        pc_layout.addWidget(self.lbl_pctrl_sub)

        # Safety Caution Banner
        self.pctrl_warn_box = QFrame(pc_card)
        warn_layout = QHBoxLayout(self.pctrl_warn_box)
        warn_layout.setContentsMargins(14, 10, 14, 10)
        warn_layout.setSpacing(10)

        self.lbl_pctrl_warn_icon = QLabel("!", self.pctrl_warn_box)
        self.lbl_pctrl_warn_icon.setFixedSize(20, 20)
        self.lbl_pctrl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_pctrl_warn_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_pctrl_warn_text = QLabel(
            "Play safely: Hold your phone firmly in your right hand (use a wrist strap if available) and keep clear space around you. On iPhone Safari, tap 'Enable Motion Sensors' after scanning.",
            self.pctrl_warn_box,
        )
        self.lbl_pctrl_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_pctrl_warn_text, stretch=1)
        pc_layout.addWidget(self.pctrl_warn_box)

        # =====================================================================
        # Pairing & QR Code Card
        # =====================================================================
        self.pctrl_pair_box = QFrame(pc_card)
        self.pctrl_pair_box.setObjectName("settingBlockPhoneCtrlPair")
        pair_layout = QHBoxLayout(self.pctrl_pair_box)
        pair_layout.setContentsMargins(14, 14, 14, 14)
        pair_layout.setSpacing(16)

        self.lbl_pctrl_qr = QLabel("Starting...", self.pctrl_pair_box)
        self.lbl_pctrl_qr.setFixedSize(164, 164)
        self.lbl_pctrl_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pair_layout.addWidget(self.lbl_pctrl_qr, alignment=Qt.AlignmentFlag.AlignTop)

        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        self.lbl_pctrl_conn_title = QLabel("Scan QR Code with your Phone", self.pctrl_pair_box)
        right_col.addWidget(self.lbl_pctrl_conn_title)

        self.lbl_pctrl_conn_info = QLabel(
            "Connect your phone to the same Wi-Fi network, scan the code, and tap 'Enable Motion Sensors'.",
            self.pctrl_pair_box,
        )
        self.lbl_pctrl_conn_info.setWordWrap(True)
        right_col.addWidget(self.lbl_pctrl_conn_info)

        self.lbl_pctrl_url = QLabel("URL: Starting local HTTPS server...", self.pctrl_pair_box)
        self.lbl_pctrl_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_pctrl_url.setWordWrap(True)
        right_col.addWidget(self.lbl_pctrl_url)

        # Network IP Selector + Refresh QR
        ip_row = QHBoxLayout()
        ip_row.setSpacing(8)

        self.cb_pctrl_ip = QComboBox(self.pctrl_pair_box)
        self.cb_pctrl_ip.setFixedHeight(32)
        self.cb_pctrl_ip.currentIndexChanged.connect(self._on_phone_ctrl_ip_changed)
        ip_row.addWidget(self.cb_pctrl_ip, stretch=1)

        self.btn_refresh_pctrl_qr = self._create_reload_button(
            self.pctrl_pair_box,
            "Refresh QR Code & Session Token",
            self._regenerate_phone_ctrl_qr,
        )
        ip_row.addWidget(self.btn_refresh_pctrl_qr)
        right_col.addLayout(ip_row)

        # Firewall button + live sensor status pill
        fw_row = QHBoxLayout()
        fw_row.setSpacing(8)

        self.btn_pctrl_firewall = QPushButton("Allow Firewall", self.pctrl_pair_box)
        self.btn_pctrl_firewall.setFixedHeight(30)
        self.btn_pctrl_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pctrl_firewall.clicked.connect(self._allow_phone_ctrl_firewall)
        fw_row.addWidget(self.btn_pctrl_firewall)

        self.lbl_pctrl_sensor_badge = QLabel("Waiting for phone...", self.pctrl_pair_box)
        fw_row.addWidget(self.lbl_pctrl_sensor_badge, stretch=1)
        right_col.addLayout(fw_row)

        right_col.addStretch()
        pair_layout.addLayout(right_col, stretch=1)
        pc_layout.addWidget(self.pctrl_pair_box)

        # =====================================================================
        # Motion Sensitivity Block
        # =====================================================================
        block_pctrl_sens = SettingBlock(
            "Motion Sensitivity",
            "Adjust how strongly your hand movements register in Just Dance",
            object_name="settingBlockPhoneCtrlSens",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=96,
            parent=pc_card,
        )
        sens_layout = block_pctrl_sens.content_layout

        self.cb_pctrl_sens = QComboBox(block_pctrl_sens)
        self.cb_pctrl_sens.setFixedHeight(32)
        self.cb_pctrl_sens.addItem("Standard (Recommended)")
        self.cb_pctrl_sens.addItem("High (Fast & Energetic)")
        self.cb_pctrl_sens.addItem("Gentle (Smoother Moves)")
        cur_s = float(self.cfg.get("phone_ctrl_sensitivity", 1.0))
        if abs(cur_s - 1.25) < 0.05:
            self.cb_pctrl_sens.setCurrentIndex(1)
        elif abs(cur_s - 0.85) < 0.05:
            self.cb_pctrl_sens.setCurrentIndex(2)
        else:
            self.cb_pctrl_sens.setCurrentIndex(0)
        self.cb_pctrl_sens.currentIndexChanged.connect(self._on_phone_ctrl_sens_changed)
        sens_layout.addWidget(self.cb_pctrl_sens)
        pc_layout.addWidget(block_pctrl_sens)

        # =====================================================================
        # Just Dance Motion Link (PS Move ZCM2 Bridge)
        # =====================================================================
        self.pctrl_bridge_box = QFrame(pc_card)
        self.pctrl_bridge_box.setObjectName("settingBlockPhoneCtrlBridge")
        br_layout = QVBoxLayout(self.pctrl_bridge_box)
        br_layout.setContentsMargins(14, 12, 14, 12)
        br_layout.setSpacing(8)

        self.lbl_pctrl_br_title = QLabel("Just Dance Motion Link", self.pctrl_bridge_box)
        br_layout.addWidget(self.lbl_pctrl_br_title)

        self.lbl_pctrl_br_desc = QLabel(
            "Connects your phone directly to Just Dance (Legacy Lab & Legacy 2018) as a PlayStation Move controller with virtual menu buttons, live Player Color glow, and vibration on Android.",
            self.pctrl_bridge_box,
        )
        self.lbl_pctrl_br_desc.setWordWrap(True)
        br_layout.addWidget(self.lbl_pctrl_br_desc)

        self.pctrl_status_box = QFrame(self.pctrl_bridge_box)
        self.pctrl_status_box.setFixedHeight(32)
        st_layout = QHBoxLayout(self.pctrl_status_box)
        st_layout.setContentsMargins(8, 0, 8, 0)
        st_layout.setSpacing(8)

        self.lbl_pctrl_swatch = QLabel("", self.pctrl_status_box)
        self.lbl_pctrl_swatch.setFixedSize(12, 12)
        self.lbl_pctrl_swatch.setStyleSheet(
            "background-color: #00439C; border: 1px solid #CBD5E1; border-radius: 6px;"
        )
        st_layout.addWidget(self.lbl_pctrl_swatch)

        self.lbl_pctrl_pm_status = QLabel("Status: Ready (Scan QR & start controller session)", self.pctrl_status_box)
        st_layout.addWidget(self.lbl_pctrl_pm_status, stretch=1)
        br_layout.addWidget(self.pctrl_status_box)

        self.chk_pctrl_sync_fb = QCheckBox(
            "Sync Player Color Glow && Vibration Feedback to Phone Screen",
            self.pctrl_bridge_box,
        )
        self.chk_pctrl_sync_fb.setChecked(bool(self.cfg.get("phone_ctrl_sync_feedback", True)))
        self.chk_pctrl_sync_fb.stateChanged.connect(self._on_phone_ctrl_sync_fb_changed)
        br_layout.addWidget(self.chk_pctrl_sync_fb)

        pc_layout.addWidget(self.pctrl_bridge_box)

        layout.addWidget(pc_card)
        layout.addStretch()

        self.scroll_phone_ctrl = self._create_scroll_page(self.page_phone_ctrl)
        self.stacked_view.addWidget(self.scroll_phone_ctrl)
        self._refresh_phone_ctrl_page_theme()

    def _refresh_phone_ctrl_page_theme(self) -> None:
        dark = is_dark_mode()
        if hasattr(self, "lbl_pctrl_title"):
            self.lbl_pctrl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_sub"):
            self.lbl_pctrl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "pctrl_warn_box"):
            self.pctrl_warn_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["status_warn_bg"]};
                    border: 1px solid {PALETTE["status_warn_border"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_warn_icon"):
            self.lbl_pctrl_warn_icon.setStyleSheet(
                f"font-size: 11px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
                f"background-color: {PALETTE['status_warn']}; border-radius: 10px; border: none;"
            )
        if hasattr(self, "lbl_pctrl_warn_text"):
            self.lbl_pctrl_warn_text.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
                f"color: {'#FCD34D' if dark else '#92400E'}; background: transparent; border: none;"
            )
        for obj_name, attr in (
            ("settingBlockPhoneCtrlPair", "pctrl_pair_box"),
            ("settingBlockPhoneCtrlBridge", "pctrl_bridge_box"),
        ):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(f"""
                    QFrame#{obj_name} {{
                        background-color: {PALETTE["bg_card_subtle"]};
                        border: 1px solid {PALETTE["border_subtle"]};
                        border-radius: 12px;
                    }}
                """)
        if hasattr(self, "lbl_pctrl_qr"):
            self.lbl_pctrl_qr.setStyleSheet(
                f"background-color: #FFFFFF; border: 1px solid {PALETTE['border_subtle']}; border-radius: 10px; color: #1E293B; font-size: 11px;"
            )
        for attr in ("lbl_pctrl_conn_title", "lbl_pctrl_br_title"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
                )
        for attr in ("lbl_pctrl_conn_info", "lbl_pctrl_br_desc", "lbl_pctrl_url"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
                )
        if hasattr(self, "lbl_pctrl_sensor_badge"):
            self.lbl_pctrl_sensor_badge.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
        if hasattr(self, "pctrl_status_box"):
            self.pctrl_status_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["input_bg"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 6px;
                    padding: 0px 8px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_pm_status"):
            self.lbl_pctrl_pm_status.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "btn_pctrl_firewall"):
            self.btn_pctrl_firewall.setStyleSheet(f"""
                QPushButton {{
                    background-color: {PALETTE["bg_card"]};
                    color: {PALETTE["ps_blue"]};
                    font-family: '{self.font_heading}', sans-serif;
                    font-size: 11px;
                    font-weight: bold;
                    border: 1px solid {PALETTE["tab_gray_border"]};
                    border-radius: 6px;
                    padding: 4px 12px;
                }}
                QPushButton:hover {{
                    border-color: {PALETTE["ps_blue"]};
                    background-color: {PALETTE["bg_card_hover"]};
                }}
            """)
