"""
Declarative Qt 6 Page 3 Builder: Phone Controller (1P-4P Wireless iPhone / Android Motion).
Features a clean 4-slot player pill grid (P1..P4) where:
  - Empty slots display a sleek `+ Add Player` pill that opens a centered QR Code dialog
    in front of the settings to pair the next available player.
  - Occupied slots display a live player-colored pill (Connected / Reconnecting / Dancing)
    with a dedicated `×` remove button to free that player's exclusive slot.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFrame, QSizePolicy, QDialog
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import SettingBlock


class UIPhoneCtrlPageMixin:
    """Declarative builder for Page 3 (Phone Controller — 1P-4P Wireless iOS/Android Motion)."""

    def _build_phone_ctrl_view(self):
        """Constructs Page 3: 4-Slot Phone Controller page + Centered QR Code Pairing Dialog."""
        self.page_phone_ctrl = QWidget()
        layout = QVBoxLayout(self.page_phone_ctrl)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        # =====================================================================
        # 1. MAIN UNIFIED CARD (Always Visible: 4 Player Slots + Settings)
        # =====================================================================
        self.phone_ctrl_connected_card = QFrame(self.page_phone_ctrl)
        self.phone_ctrl_connected_card.setProperty("class", "card")
        pc_layout = QVBoxLayout(self.phone_ctrl_connected_card)
        pc_layout.setContentsMargins(16, 14, 16, 14)
        pc_layout.setSpacing(12)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(8)
        hdr_text_col = QVBoxLayout()
        hdr_text_col.setSpacing(2)

        self.lbl_pctrl_title = QLabel("Phone Controller (1P–4P)", self.phone_ctrl_connected_card)
        hdr_text_col.addWidget(self.lbl_pctrl_title)

        self.lbl_pctrl_sub = QLabel(
            "Connect up to 4 iPhones or Android phones over Wi-Fi as independent PlayStation Move controllers.",
            self.phone_ctrl_connected_card,
        )
        self.lbl_pctrl_sub.setWordWrap(True)
        hdr_text_col.addWidget(self.lbl_pctrl_sub)
        hdr_row.addLayout(hdr_text_col, stretch=1)

        self.lbl_pctrl_count_badge = QLabel("0 / 4 Players", self.phone_ctrl_connected_card)
        self.lbl_pctrl_count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_row.addWidget(self.lbl_pctrl_count_badge, alignment=Qt.AlignmentFlag.AlignTop)
        pc_layout.addLayout(hdr_row)

        # 4 Player Slots Grid (2x2)
        slots_grid = QGridLayout()
        slots_grid.setSpacing(10)
        self.pctrl_slot_cards = []
        self.pctrl_slot_add_btns = []
        self.pctrl_slot_filled_boxes = []
        self.pctrl_slot_dots = []
        self.pctrl_slot_titles = []
        self.pctrl_slot_subs = []
        self.pctrl_slot_remove_btns = []

        for idx in range(4):
            slot_card = QFrame(self.phone_ctrl_connected_card)
            slot_card.setObjectName(f"pctrlSlotCard{idx}")
            slot_card.setMinimumHeight(64)
            slot_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            card_lay = QVBoxLayout(slot_card)
            card_lay.setContentsMargins(0, 0, 0, 0)
            card_lay.setSpacing(0)

            # Empty view: sleek "+ Add Player" pill button
            btn_add = QPushButton(f"+  Add Player (P{idx + 1})", slot_card)
            btn_add.setObjectName(f"btnPctrlAddSlot{idx}")
            btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_add.setMinimumHeight(64)
            btn_add.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            btn_add.setToolTip("Open QR Code to connect the next player")
            btn_add.clicked.connect(self._open_phone_ctrl_qr_dialog)
            card_lay.addWidget(btn_add)

            # Occupied view: player-colored pill + status + compact "×" remove button
            filled_box = QFrame(slot_card)
            filled_box.setObjectName(f"pctrlSlotFilled{idx}")
            filled_box.setMinimumHeight(64)
            f_lay = QHBoxLayout(filled_box)
            f_lay.setContentsMargins(12, 8, 10, 8)
            f_lay.setSpacing(10)

            dot = QLabel("", filled_box)
            dot.setFixedSize(11, 11)
            f_lay.addWidget(dot, alignment=Qt.AlignmentFlag.AlignVCenter)

            info_col = QVBoxLayout()
            info_col.setSpacing(1)
            lbl_title = QLabel(f"P{idx + 1} — Smartphone", filled_box)
            lbl_sub = QLabel("Connected", filled_box)
            info_col.addWidget(lbl_title)
            info_col.addWidget(lbl_sub)
            f_lay.addLayout(info_col, stretch=1)

            btn_rem = QPushButton("×", filled_box)
            btn_rem.setObjectName(f"btnPctrlRemoveSlot{idx}")
            btn_rem.setFixedSize(26, 26)
            btn_rem.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_rem.setToolTip(f"Remove Player {idx + 1} from this slot")
            btn_rem.clicked.connect(lambda _checked=False, s_idx=idx: self._on_remove_phone_ctrl_slot(s_idx))
            f_lay.addWidget(btn_rem, alignment=Qt.AlignmentFlag.AlignVCenter)

            filled_box.setVisible(False)
            card_lay.addWidget(filled_box)

            slots_grid.addWidget(slot_card, idx // 2, idx % 2)
            self.pctrl_slot_cards.append(slot_card)
            self.pctrl_slot_add_btns.append(btn_add)
            self.pctrl_slot_filled_boxes.append(filled_box)
            self.pctrl_slot_dots.append(dot)
            self.pctrl_slot_titles.append(lbl_title)
            self.pctrl_slot_subs.append(lbl_sub)
            self.pctrl_slot_remove_btns.append(btn_rem)

        pc_layout.addLayout(slots_grid)

        # Safety Caution Banner
        self.pctrl_warn_box = QFrame(self.phone_ctrl_connected_card)
        warn_layout = QHBoxLayout(self.pctrl_warn_box)
        warn_layout.setContentsMargins(14, 9, 14, 9)
        warn_layout.setSpacing(10)

        self.lbl_pctrl_warn_icon = QLabel("!", self.pctrl_warn_box)
        self.lbl_pctrl_warn_icon.setFixedSize(20, 20)
        self.lbl_pctrl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_pctrl_warn_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_pctrl_warn_text = QLabel(
            "Play safely: Hold your phone firmly in your right hand and keep clear space around you. Swipe the touchpad to navigate, hold the edge to scroll, or tap to select.",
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
            min_height=92,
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
            "Connects up to 4 phones directly to Legacy Lab & Legacy 2018 as independent PlayStation Move controllers with Auto Dance Lock and player color sync.",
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
            "background-color: #0070D1; border: 1px solid #CBD5E1; border-radius: 6px;"
        )
        st_layout.addWidget(self.lbl_pctrl_swatch)

        self.lbl_pctrl_pm_status = QLabel("Status: Click '+ Add Player' to pair a phone", self.pctrl_status_box)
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

        # =====================================================================
        # 2. CENTERED QR PAIRING MODAL DIALOG (Opens in front of settings)
        # =====================================================================
        self._build_phone_ctrl_qr_dialog()

        self.scroll_phone_ctrl = self._create_scroll_page(self.page_phone_ctrl)
        self.stacked_view.addWidget(self.scroll_phone_ctrl)
        self._refresh_phone_ctrl_page_theme()

    def _build_phone_ctrl_qr_dialog(self):
        """Constructs the centered modal QR Code pairing window shown in front of settings."""
        self.pctrl_qr_dialog = QDialog(self)
        self.pctrl_qr_dialog.setWindowTitle("Add Player — Phone Controller")
        self.pctrl_qr_dialog.setModal(True)
        self.pctrl_qr_dialog.setMinimumWidth(460)
        self.pctrl_qr_dialog.setMaximumWidth(540)
        self.pctrl_qr_dialog.setObjectName("phoneCtrlQrDialog")

        dlg_lay = QVBoxLayout(self.pctrl_qr_dialog)
        dlg_lay.setContentsMargins(20, 18, 20, 16)
        dlg_lay.setSpacing(14)

        self.lbl_pctrl_dlg_title = QLabel("Add Player via QR Code", self.pctrl_qr_dialog)
        dlg_lay.addWidget(self.lbl_pctrl_dlg_title)

        qr_row = QHBoxLayout()
        qr_row.setSpacing(18)

        qr_left_col = QVBoxLayout()
        qr_left_col.setSpacing(6)
        qr_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.pctrl_qr_frame_box = QFrame(self.pctrl_qr_dialog)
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

        self.lbl_pctrl_qr_caption = QLabel("Scan with your phone", self.pctrl_qr_dialog)
        self.lbl_pctrl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_left_col.addWidget(self.lbl_pctrl_qr_caption)
        qr_row.addLayout(qr_left_col)

        instr_col = QVBoxLayout()
        instr_col.setSpacing(10)

        self.lbl_pctrl_qr_hdr = QLabel("How to Connect", self.pctrl_qr_dialog)
        instr_col.addWidget(self.lbl_pctrl_qr_hdr)

        self.lbl_pctrl_steps = QLabel(
            "<div style='line-height: 145%;'>"
            "<b>1. Same Wi-Fi</b> — Join the same network as this PC.<br>"
            "<b>2. Scan QR Code</b> — New phones fill the next empty slot automatically.<br>"
            "<b>3. Allow Motion</b> — Tap <b>Advanced → Proceed</b> if prompted, then tap the screen to allow Motion Sensors."
            "</div>",
            self.pctrl_qr_dialog,
        )
        self.lbl_pctrl_steps.setWordWrap(True)
        instr_col.addWidget(self.lbl_pctrl_steps)
        instr_col.addStretch()

        url_bar = QHBoxLayout()
        url_bar.setSpacing(6)

        self.lbl_pctrl_url = QLabel("https://127.0.0.1:8444", self.pctrl_qr_dialog)
        self.lbl_pctrl_url.setMinimumWidth(0)
        self.lbl_pctrl_url.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_pctrl_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        url_bar.addWidget(self.lbl_pctrl_url, stretch=1)

        self.btn_refresh_pctrl_qr = self._create_reload_button(
            self.pctrl_qr_dialog,
            "Refresh link and reset all player slots",
            self._regenerate_phone_ctrl_qr,
        )
        url_bar.addWidget(self.btn_refresh_pctrl_qr)

        instr_col.addLayout(url_bar)
        qr_row.addLayout(instr_col, stretch=1)
        dlg_lay.addLayout(qr_row)

        # Troubleshooting pill (Wi-Fi adapter & Firewall controls)
        self.pctrl_troubleshoot_pill = QFrame(self.pctrl_qr_dialog)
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
        dlg_lay.addWidget(self.pctrl_troubleshoot_pill)

        footer_row = QHBoxLayout()
        footer_row.addStretch()
        self.btn_pctrl_qr_close = QPushButton("Close", self.pctrl_qr_dialog)
        self.btn_pctrl_qr_close.setProperty("class", "btn_secondary")
        self.btn_pctrl_qr_close.setFixedHeight(32)
        self.btn_pctrl_qr_close.setMinimumWidth(90)
        self.btn_pctrl_qr_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pctrl_qr_close.clicked.connect(self.pctrl_qr_dialog.close)
        footer_row.addWidget(self.btn_pctrl_qr_close)
        dlg_lay.addLayout(footer_row)

    def _refresh_phone_ctrl_page_theme(self) -> None:
        dark = is_dark_mode()
        if hasattr(self, "pctrl_qr_dialog"):
            self.pctrl_qr_dialog.setStyleSheet(f"""
                QDialog#phoneCtrlQrDialog {{
                    background-color: {PALETTE["bg_card"]};
                    color: {PALETTE["text_main"]};
                }}
            """)
        if hasattr(self, "lbl_pctrl_dlg_title"):
            self.lbl_pctrl_dlg_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 15px; font-weight: 700; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_pctrl_count_badge"):
            self.lbl_pctrl_count_badge.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 700; color: {PALETTE['ps_blue']}; "
                f"background-color: {PALETTE['ps_blue_tint']}; border: 1px solid {PALETTE['ps_blue_border']}; "
                f"border-radius: 10px; padding: 4px 10px;"
            )
        if hasattr(self, "pctrl_slot_add_btns"):
            for btn in self.pctrl_slot_add_btns:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        font-family: '{self.font_heading}';
                        font-size: 12px;
                        font-weight: 700;
                        color: {PALETTE['text_muted']};
                        background-color: {PALETTE['bg_card_subtle']};
                        border: 1.5px dashed {PALETTE['input_border']};
                        border-radius: 14px;
                        padding: 8px 12px;
                    }}
                    QPushButton:hover {{
                        color: {PALETTE['ps_blue']};
                        background-color: {PALETTE['ps_blue_tint']};
                        border-color: {PALETTE['ps_blue']};
                    }}
                """)
        if hasattr(self, "pctrl_slot_remove_btns"):
            for btn in self.pctrl_slot_remove_btns:
                btn.setStyleSheet(f"""
                    QPushButton {{
                        font-family: '{self.font_heading}';
                        font-size: 15px;
                        font-weight: 700;
                        color: {PALETTE['text_muted']};
                        background-color: transparent;
                        border: 1px solid transparent;
                        border-radius: 13px;
                        padding: 0px;
                    }}
                    QPushButton:hover {{
                        color: {PALETTE['status_err']};
                        background-color: {PALETTE['status_err_bg']};
                        border-color: {PALETTE['status_err_border']};
                    }}
                """)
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
                f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: 700; color: {PALETTE['text_main']}; background: transparent; border: none;"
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
        if hasattr(self, "_update_phone_ctrl_status"):
            try:
                self._update_phone_ctrl_status()
            except Exception:
                pass
