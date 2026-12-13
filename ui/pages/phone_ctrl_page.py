"""
Declarative Qt 6 Page 3 Builder: Phone Controller (iPhone / Android Motion via Wi-Fi).
Mirrors the clean Phone Camera two-state UX:
  1. Disconnected View (`phone_ctrl_disconnected_box`): ONLY the status balloon + two-zone
     QR pairing card (QR code, numbered steps, selectable URL, Wi-Fi adapter & Firewall).
  2. Connected View (`phone_ctrl_connected_card`): QR disappears; reveals Connected Phone
     readout (with live 3D accelerometer), safety caution, Motion Sensitivity, and Just Dance
     Motion Link (PS Move ZCM2) live status card.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFrame, QSizePolicy
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import SettingBlock


class UIPhoneCtrlPageMixin:
    """Declarative builder for Page 3 (Phone Controller — Wireless iOS/Android Motion)."""

    def _build_phone_ctrl_view(self):
        """Constructs Page 3: Phone Controller (Disconnected QR-only view + Connected settings view)."""
        self.page_phone_ctrl = QWidget()
        layout = QVBoxLayout(self.page_phone_ctrl)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        # =====================================================================
        # 1. DISCONNECTED VIEW (Status Balloon + Clean Two-Zone QR Pairing Card)
        # =====================================================================
        self.phone_ctrl_disconnected_box = QWidget(self.page_phone_ctrl)
        disc_layout = QVBoxLayout(self.phone_ctrl_disconnected_box)
        disc_layout.setContentsMargins(0, 0, 0, 0)
        disc_layout.setSpacing(10)

        # 1.1 Compact Status Balloon
        self.phone_ctrl_status_card = QFrame(self.phone_ctrl_disconnected_box)
        self.phone_ctrl_status_card.setProperty("class", "status_balloon")
        bal_layout = QHBoxLayout(self.phone_ctrl_status_card)
        bal_layout.setContentsMargins(16, 12, 16, 12)
        bal_layout.setSpacing(12)

        self.lbl_pctrl_status_icon = QLabel(self.phone_ctrl_status_card)
        self.lbl_pctrl_status_icon.setPixmap(self.pix_status_warn)
        self.lbl_pctrl_status_icon.setFixedSize(34, 34)
        self.lbl_pctrl_status_icon.setScaledContents(True)
        self.lbl_pctrl_status_icon.setStyleSheet("background: transparent; border: none;")
        bal_layout.addWidget(self.lbl_pctrl_status_icon)

        bal_text_col = QVBoxLayout()
        bal_text_col.setSpacing(1)
        self.lbl_pctrl_conn_title = QLabel("Waiting for Phone Controller", self.phone_ctrl_status_card)
        self.lbl_pctrl_conn_info = QLabel(
            "Use your iPhone or Android smartphone as a wireless motion controller directly on your phone browser.",
            self.phone_ctrl_status_card,
        )
        self.lbl_pctrl_conn_info.setWordWrap(True)
        bal_text_col.addWidget(self.lbl_pctrl_conn_title)
        bal_text_col.addWidget(self.lbl_pctrl_conn_info)
        bal_layout.addLayout(bal_text_col, stretch=1)
        disc_layout.addWidget(self.phone_ctrl_status_card)

        # 1.2 Clean Two-Zone QR Pairing Card (mirrors Phone Camera)
        self.pctrl_pair_box = QFrame(self.phone_ctrl_disconnected_box)
        self.pctrl_pair_box.setProperty("class", "card")
        qr_card_layout = QVBoxLayout(self.pctrl_pair_box)
        qr_card_layout.setContentsMargins(18, 16, 18, 14)
        qr_card_layout.setSpacing(14)

        qr_row = QHBoxLayout()
        qr_row.setSpacing(18)

        # Left column: QR Code inside crisp framed card + caption
        qr_left_col = QVBoxLayout()
        qr_left_col.setSpacing(6)
        qr_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.pctrl_qr_frame_box = QFrame(self.pctrl_pair_box)
        self.pctrl_qr_frame_box.setFixedSize(168, 168)
        qr_box_layout = QVBoxLayout(self.pctrl_qr_frame_box)
        qr_box_layout.setContentsMargins(8, 8, 8, 8)
        qr_box_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_pctrl_qr = QLabel("Starting...", self.pctrl_qr_frame_box)
        self.lbl_pctrl_qr.setFixedSize(150, 150)
        self.lbl_pctrl_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_pctrl_qr.setStyleSheet("background: transparent; border: none; color: #1E293B; font-size: 11px;")
        qr_box_layout.addWidget(self.lbl_pctrl_qr)
        qr_left_col.addWidget(self.pctrl_qr_frame_box)

        self.lbl_pctrl_qr_caption = QLabel("Scan with your phone", self.pctrl_pair_box)
        self.lbl_pctrl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_left_col.addWidget(self.lbl_pctrl_qr_caption)
        qr_row.addLayout(qr_left_col)

        # Right column: Clear numbered steps + Direct link bar
        instr_col = QVBoxLayout()
        instr_col.setSpacing(10)

        self.lbl_pctrl_qr_hdr = QLabel("How to Connect", self.pctrl_pair_box)
        instr_col.addWidget(self.lbl_pctrl_qr_hdr)

        self.lbl_pctrl_steps = QLabel(
            "<div style='line-height: 145%;'>"
            "<b>1. Same Wi-Fi</b> — Join the same network as this PC.<br>"
            "<b>2. Scan QR Code</b> — Point your phone camera here or open the link below.<br>"
            "<b>3. Enable Motion</b> — Tap <b>Advanced → Proceed</b> if prompted, then allow <b>Enable Motion Sensors</b>."
            "</div>",
            self.pctrl_pair_box,
        )
        self.lbl_pctrl_steps.setWordWrap(True)
        instr_col.addWidget(self.lbl_pctrl_steps)
        instr_col.addStretch()

        url_bar = QHBoxLayout()
        url_bar.setSpacing(6)

        self.lbl_pctrl_url = QLabel("https://127.0.0.1:8444", self.pctrl_pair_box)
        self.lbl_pctrl_url.setMinimumWidth(0)
        self.lbl_pctrl_url.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_pctrl_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        url_bar.addWidget(self.lbl_pctrl_url, stretch=1)

        self.btn_refresh_pctrl_qr = self._create_reload_button(
            self.pctrl_pair_box,
            "Refresh link and QR Code",
            self._regenerate_phone_ctrl_qr,
        )
        url_bar.addWidget(self.btn_refresh_pctrl_qr)

        instr_col.addLayout(url_bar)
        qr_row.addLayout(instr_col, stretch=1)
        qr_card_layout.addLayout(qr_row)

        # Troubleshooting pill (Wi-Fi adapter & Firewall controls)
        self.pctrl_troubleshoot_pill = QFrame(self.pctrl_pair_box)
        self.pctrl_troubleshoot_pill.setObjectName("phoneCtrlTroubleshootPill")
        pill_layout = QVBoxLayout(self.pctrl_troubleshoot_pill)
        pill_layout.setContentsMargins(14, 10, 14, 10)
        pill_layout.setSpacing(8)

        self.lbl_pctrl_net_help = QLabel(
            "<b>Can't connect?</b> Switch your PC's Wi-Fi adapter or allow Windows Firewall if the page won't open.",
            self.pctrl_troubleshoot_pill,
        )
        self.lbl_pctrl_net_help.setWordWrap(True)
        pill_layout.addWidget(self.lbl_pctrl_net_help)

        net_bar = QHBoxLayout()
        net_bar.setSpacing(8)

        self.cb_pctrl_ip = QComboBox(self.pctrl_troubleshoot_pill)
        self.cb_pctrl_ip.setFixedHeight(30)
        self.cb_pctrl_ip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_pctrl_ip.setMinimumContentsLength(14)
        self.cb_pctrl_ip.setMinimumWidth(140)
        self.cb_pctrl_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cb_pctrl_ip.view().setMinimumWidth(280)
        self.cb_pctrl_ip.setToolTip("Pick your PC's Wi-Fi or Ethernet address if your phone can't reach it")
        self.cb_pctrl_ip.currentIndexChanged.connect(self._on_phone_ctrl_ip_changed)
        net_bar.addWidget(self.cb_pctrl_ip, stretch=1)

        self.btn_pctrl_firewall = QPushButton("Allow Firewall", self.pctrl_troubleshoot_pill)
        self.btn_pctrl_firewall.setProperty("class", "btn_secondary")
        self.btn_pctrl_firewall.setFixedHeight(30)
        self.btn_pctrl_firewall.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_pctrl_firewall.setToolTip(
            "Allow Phone Controller through Windows Firewall if the page won't open on your phone"
        )
        self.btn_pctrl_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pctrl_firewall.clicked.connect(self._allow_phone_ctrl_firewall)
        net_bar.addWidget(self.btn_pctrl_firewall)

        pill_layout.addLayout(net_bar)
        qr_card_layout.addWidget(self.pctrl_troubleshoot_pill)

        disc_layout.addWidget(self.pctrl_pair_box)
        layout.addWidget(self.phone_ctrl_disconnected_box)

        # =====================================================================
        # 2. CONNECTED VIEW (Shown only when smartphone connects; QR disappears)
        # =====================================================================
        self.phone_ctrl_connected_card = QFrame(self.page_phone_ctrl)
        self.phone_ctrl_connected_card.setProperty("class", "card")
        pc_layout = QVBoxLayout(self.phone_ctrl_connected_card)
        pc_layout.setContentsMargins(16, 14, 16, 14)
        pc_layout.setSpacing(10)

        self.lbl_pctrl_title = QLabel("Phone Controller", self.phone_ctrl_connected_card)
        pc_layout.addWidget(self.lbl_pctrl_title)

        self.lbl_pctrl_sub = QLabel(
            "Wireless motion controller connected over Wi-Fi (PlayStation Move ZCM2).",
            self.phone_ctrl_connected_card,
        )
        self.lbl_pctrl_sub.setWordWrap(True)
        pc_layout.addWidget(self.lbl_pctrl_sub)

        # Connected Smartphone Info & Live IMU Readout
        block_pctrl_dev = SettingBlock(
            "Connected Phone",
            object_name="settingBlockPhoneCtrlDev",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=76,
            parent=self.phone_ctrl_connected_card,
        )
        dev_layout = block_pctrl_dev.content_layout

        self.lbl_pctrl_sensor_badge = QLabel("Phone connected over Wi-Fi", block_pctrl_dev)
        dev_layout.addWidget(self.lbl_pctrl_sensor_badge)

        self.lbl_pctrl_accel = QLabel("3D Accelerometer: Waiting for motion sensors...", block_pctrl_dev)
        dev_layout.addWidget(self.lbl_pctrl_accel)
        pc_layout.addWidget(block_pctrl_dev)

        # Safety Caution Banner
        self.pctrl_warn_box = QFrame(self.phone_ctrl_connected_card)
        warn_layout = QHBoxLayout(self.pctrl_warn_box)
        warn_layout.setContentsMargins(14, 10, 14, 10)
        warn_layout.setSpacing(10)

        self.lbl_pctrl_warn_icon = QLabel("!", self.pctrl_warn_box)
        self.lbl_pctrl_warn_icon.setFixedSize(20, 20)
        self.lbl_pctrl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_pctrl_warn_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_pctrl_warn_text = QLabel(
            "Play safely: Hold your phone firmly in your right hand and keep clear space around you. Use the on-screen D-Pad and Enter / Backspace / Shift keys to navigate menus.",
            self.pctrl_warn_box,
        )
        self.lbl_pctrl_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_pctrl_warn_text, stretch=1)
        pc_layout.addWidget(self.pctrl_warn_box)

        # Motion Sensitivity Block
        block_pctrl_sens = SettingBlock(
            "Motion Sensitivity",
            "Adjust how strongly your hand movements register in Just Dance",
            object_name="settingBlockPhoneCtrlSens",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=96,
            parent=self.phone_ctrl_connected_card,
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

        # Just Dance Motion Link (PS Move ZCM2 Bridge)
        self.pctrl_bridge_box = QFrame(self.phone_ctrl_connected_card)
        self.pctrl_bridge_box.setObjectName("settingBlockPhoneCtrlBridge")
        br_layout = QVBoxLayout(self.pctrl_bridge_box)
        br_layout.setContentsMargins(14, 12, 14, 12)
        br_layout.setSpacing(8)

        self.lbl_pctrl_br_title = QLabel("Just Dance Motion Link", self.pctrl_bridge_box)
        br_layout.addWidget(self.lbl_pctrl_br_title)

        self.lbl_pctrl_br_desc = QLabel(
            "Connects your phone directly to Legacy Lab & Legacy 2018 as a PlayStation Move controller with virtual menu buttons and vibration on Android.",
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

        self.lbl_pctrl_pm_status = QLabel("Status: Ready (Click 'START PHONE CONTROLLER')", self.pctrl_status_box)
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
        layout.addWidget(self.phone_ctrl_connected_card)
        layout.addStretch()

        # Default to Disconnected QR-only view until a phone pairs
        self.phone_ctrl_disconnected_box.setVisible(True)
        self.phone_ctrl_connected_card.setVisible(False)

        self.scroll_phone_ctrl = self._create_scroll_page(self.page_phone_ctrl)
        self.stacked_view.addWidget(self.scroll_phone_ctrl)
        self._refresh_phone_ctrl_page_theme()

    def _refresh_phone_ctrl_page_theme(self) -> None:
        dark = is_dark_mode()
        if hasattr(self, "lbl_pctrl_status_icon") and hasattr(self, "pix_status_warn"):
            self.lbl_pctrl_status_icon.setPixmap(self.pix_status_warn)
        if hasattr(self, "lbl_pctrl_conn_title"):
            self.lbl_pctrl_conn_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_conn_info"):
            self.lbl_pctrl_conn_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "pctrl_qr_frame_box"):
            self.pctrl_qr_frame_box.setStyleSheet(f"""
                QFrame {{
                    background-color: #FFFFFF;
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 14px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_qr_caption"):
            self.lbl_pctrl_qr_caption.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_dim']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_qr_hdr"):
            self.lbl_pctrl_qr_hdr.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_steps"):
            self.lbl_pctrl_steps.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_url"):
            url_border = PALETTE["ps_blue_border"] if dark else "#D7E7FF"
            self.lbl_pctrl_url.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; color: {PALETTE['ps_blue']}; "
                f"background-color: {PALETTE['ps_blue_tint']}; padding: 7px 11px; border-radius: 9px; border: 1px solid {url_border};"
            )
        if hasattr(self, "pctrl_troubleshoot_pill"):
            self.pctrl_troubleshoot_pill.setStyleSheet(f"""
                QFrame#phoneCtrlTroubleshootPill {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_net_help"):
            self.lbl_pctrl_net_help.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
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
        if hasattr(self, "pctrl_bridge_box"):
            self.pctrl_bridge_box.setStyleSheet(f"""
                QFrame#settingBlockPhoneCtrlBridge {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 12px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_br_title"):
            self.lbl_pctrl_br_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_br_desc"):
            self.lbl_pctrl_br_desc.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_accel"):
            self.lbl_pctrl_accel.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; color: {PALETTE['text_muted']}; background: transparent; border: none;"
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
        if hasattr(self, "_refresh_phone_ctrl_firewall_button"):
            self._refresh_phone_ctrl_firewall_button()
