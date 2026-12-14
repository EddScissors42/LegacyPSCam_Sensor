"""
Declarative Qt 6 Page 3 Builder: Phone Controller (1P-4P Wireless iPhone / Android Motion).
Features a clean 4-slot player pill grid (P1..P4) where:
  - Empty slots display a sleek `+ Add Player` pill that opens a centered QR Code dialog
    in front of the settings to pair the next available player.
  - Occupied slots display a live player-colored pill (Connected / Reconnecting / Dancing)
    with a dedicated `×` remove button to free that player's exclusive slot.
"""
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QFrame, QSizePolicy, QDialog
)

from ui.theme import PALETTE, is_dark_mode
from ui.widgets import CardSectionHeader, SettingRow, SegmentedControl, SyncedHiddenCombo


class UIPhoneCtrlPageMixin:
    """Declarative builder for Page 3 (Phone Controller — 1P-4P Wireless iOS/Android Motion)."""

    def _build_phone_ctrl_view(self):
        """Constructs Page 3: 4-Slot Phone Controller page + Centered QR Code Pairing Dialog."""
        self.page_phone_ctrl = QWidget()
        layout = QVBoxLayout(self.page_phone_ctrl)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        self._pctrl_theme_widgets = []

        # =====================================================================
        # 1. FIRST-CONNECTION INLINE QR PAIRING CARD (Shown when 0 players linked)
        #    Matches Phone Camera's clean QR-front-and-center onboarding view.
        # =====================================================================
        self.phone_ctrl_disconnected_box = QWidget(self.page_phone_ctrl)
        pc_disc_lay = QVBoxLayout(self.phone_ctrl_disconnected_box)
        pc_disc_lay.setContentsMargins(0, 0, 0, 0)
        pc_disc_lay.setSpacing(10)

        self.phone_ctrl_qr_card = QFrame(self.phone_ctrl_disconnected_box)
        self.phone_ctrl_qr_card.setProperty("class", "card")
        qr_card_lay = QVBoxLayout(self.phone_ctrl_qr_card)
        qr_card_lay.setContentsMargins(0, 0, 0, 6)
        qr_card_lay.setSpacing(0)

        hdr_pc_qr = CardSectionHeader(
            "Phone Controller",
            "Connect your iPhone or Android on the same Wi-Fi to play.",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.phone_ctrl_qr_card,
        )
        self._pctrl_theme_widgets.append(hdr_pc_qr)
        qr_card_lay.addWidget(hdr_pc_qr)

        inline_qr_body = QWidget(self.phone_ctrl_qr_card)
        inline_qr_row = QHBoxLayout(inline_qr_body)
        inline_qr_row.setContentsMargins(18, 16, 18, 14)
        inline_qr_row.setSpacing(20)

        inline_left_col = QVBoxLayout()
        inline_left_col.setSpacing(6)
        inline_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.pctrl_inline_qr_frame_box = QFrame(inline_qr_body)
        self.pctrl_inline_qr_frame_box.setFixedSize(172, 172)
        inline_box_lay = QVBoxLayout(self.pctrl_inline_qr_frame_box)
        inline_box_lay.setContentsMargins(8, 8, 8, 8)
        inline_box_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_pctrl_inline_qr = QLabel("Starting...", self.pctrl_inline_qr_frame_box)
        self.lbl_pctrl_inline_qr.setFixedSize(154, 154)
        self.lbl_pctrl_inline_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_pctrl_inline_qr.setStyleSheet("background: transparent; border: none; color: #1E293B; font-size: 11px;")
        inline_box_lay.addWidget(self.lbl_pctrl_inline_qr)
        inline_left_col.addWidget(self.pctrl_inline_qr_frame_box)

        self.lbl_pctrl_inline_qr_caption = QLabel("Scan with your phone", inline_qr_body)
        self.lbl_pctrl_inline_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        inline_left_col.addWidget(self.lbl_pctrl_inline_qr_caption)
        inline_qr_row.addLayout(inline_left_col)

        inline_instr_col = QVBoxLayout()
        inline_instr_col.setSpacing(10)

        self.lbl_pctrl_inline_qr_hdr = QLabel("How to Connect", inline_qr_body)
        inline_instr_col.addWidget(self.lbl_pctrl_inline_qr_hdr)

        self.lbl_pctrl_inline_steps = QLabel(
            "<div style='line-height: 155%;'>"
            "<b>1.</b> Join the same Wi-Fi as this PC.<br>"
            "<b>2.</b> Scan the QR Code with your phone camera.<br>"
            "<b>3.</b> Tap <b>Advanced → Proceed</b> if asked, then allow Motion Sensors."
            "</div>",
            inline_qr_body,
        )
        self.lbl_pctrl_inline_steps.setWordWrap(True)
        inline_instr_col.addWidget(self.lbl_pctrl_inline_steps)
        inline_instr_col.addStretch()

        inline_btn_row = QHBoxLayout()
        inline_btn_row.setSpacing(8)
        self.btn_refresh_pctrl_inline_qr = QPushButton("  New QR Code", inline_qr_body)
        self.btn_refresh_pctrl_inline_qr.setProperty("class", "btn_secondary")
        self.btn_refresh_pctrl_inline_qr.setFixedHeight(32)
        self.btn_refresh_pctrl_inline_qr.setIcon(getattr(self, "icon_reload", QIcon()))
        self.btn_refresh_pctrl_inline_qr.setIconSize(QSize(13, 13))
        self.btn_refresh_pctrl_inline_qr.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_pctrl_inline_qr.setToolTip("Generate a fresh QR Code")
        self.btn_refresh_pctrl_inline_qr.clicked.connect(self._regenerate_phone_ctrl_qr)
        inline_btn_row.addWidget(self.btn_refresh_pctrl_inline_qr)
        inline_btn_row.addStretch()
        inline_instr_col.addLayout(inline_btn_row)

        inline_qr_row.addLayout(inline_instr_col, stretch=1)
        qr_card_lay.addWidget(inline_qr_body)

        inline_net_div_wrap = QHBoxLayout()
        inline_net_div_wrap.setContentsMargins(16, 0, 16, 0)
        self.pctrl_inline_net_divider = QFrame(self.phone_ctrl_qr_card)
        self.pctrl_inline_net_divider.setFixedHeight(1)
        inline_net_div_wrap.addWidget(self.pctrl_inline_net_divider)
        qr_card_lay.addLayout(inline_net_div_wrap)

        inline_net_footer = QWidget(self.phone_ctrl_qr_card)
        inline_net_lay = QVBoxLayout(inline_net_footer)
        inline_net_lay.setContentsMargins(16, 10, 16, 8)
        inline_net_lay.setSpacing(7)

        self.lbl_pctrl_inline_net_help = QLabel(
            "<b>Can't connect?</b> Switch network adapter or allow Windows Firewall.",
            inline_net_footer,
        )
        self.lbl_pctrl_inline_net_help.setWordWrap(True)
        inline_net_lay.addWidget(self.lbl_pctrl_inline_net_help)

        inline_net_bar = QHBoxLayout()
        inline_net_bar.setSpacing(8)

        self.cb_pctrl_inline_ip = QComboBox(inline_net_footer)
        self.cb_pctrl_inline_ip.setFixedHeight(30)
        self.cb_pctrl_inline_ip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_pctrl_inline_ip.setMinimumContentsLength(14)
        self.cb_pctrl_inline_ip.setMinimumWidth(140)
        self.cb_pctrl_inline_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cb_pctrl_inline_ip.view().setMinimumWidth(280)
        self.cb_pctrl_inline_ip.setToolTip("Select your PC's Wi-Fi or Ethernet address")
        self.cb_pctrl_inline_ip.currentIndexChanged.connect(
            lambda idx: self._on_phone_ctrl_ip_changed(idx, source_combo=self.cb_pctrl_inline_ip)
        )
        inline_net_bar.addWidget(self.cb_pctrl_inline_ip, stretch=1)

        self.btn_pctrl_inline_firewall = QPushButton("Allow Firewall", inline_net_footer)
        self.btn_pctrl_inline_firewall.setProperty("class", "btn_secondary")
        self.btn_pctrl_inline_firewall.setFixedHeight(30)
        self.btn_pctrl_inline_firewall.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_pctrl_inline_firewall.setToolTip("Allow Phone Controller through Windows Firewall")
        self.btn_pctrl_inline_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pctrl_inline_firewall.clicked.connect(self._allow_phone_ctrl_firewall)
        inline_net_bar.addWidget(self.btn_pctrl_inline_firewall)

        inline_net_lay.addLayout(inline_net_bar)
        qr_card_lay.addWidget(inline_net_footer)

        pc_disc_lay.addWidget(self.phone_ctrl_qr_card)
        layout.addWidget(self.phone_ctrl_disconnected_box)

        # =====================================================================
        # 2. CONNECTED MULTI-SLOT CARD (Shown once >= 1 player connects)
        # =====================================================================
        self.phone_ctrl_connected_card = QFrame(self.page_phone_ctrl)
        self.phone_ctrl_connected_card.setProperty("class", "card")
        self.phone_ctrl_connected_card.setVisible(False)
        pc_layout = QVBoxLayout(self.phone_ctrl_connected_card)
        pc_layout.setContentsMargins(0, 0, 0, 4)
        pc_layout.setSpacing(0)

        hdr_pc = CardSectionHeader(
            "Phone Controller",
            "Connect up to 4 phones over Wi-Fi to play",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.phone_ctrl_connected_card,
        )
        self.lbl_pctrl_title = hdr_pc.lbl_title
        self.lbl_pctrl_sub = hdr_pc.lbl_subtitle
        self.lbl_pctrl_count_badge = QLabel("0 / 4 Players", hdr_pc)
        self.lbl_pctrl_count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_pc.right_layout.addWidget(self.lbl_pctrl_count_badge)
        self._pctrl_theme_widgets.append(hdr_pc)
        pc_layout.addWidget(hdr_pc)

        # Body area: Safety Note ABOVE 4 Player Slots Grid
        slots_body = QWidget(self.phone_ctrl_connected_card)
        slots_body_lay = QVBoxLayout(slots_body)
        slots_body_lay.setContentsMargins(16, 14, 16, 12)
        slots_body_lay.setSpacing(12)

        # Compact Safety Caution Banner (positioned above player slots)
        self.pctrl_warn_box = QFrame(slots_body)
        warn_layout = QHBoxLayout(self.pctrl_warn_box)
        warn_layout.setContentsMargins(12, 8, 12, 8)
        warn_layout.setSpacing(9)

        self.lbl_pctrl_warn_icon = QLabel("!", self.pctrl_warn_box)
        self.lbl_pctrl_warn_icon.setFixedSize(18, 18)
        self.lbl_pctrl_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_pctrl_warn_icon, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.lbl_pctrl_warn_text = QLabel(
            "Hold your phone firmly in your right hand and keep clear space around you.",
            self.pctrl_warn_box,
        )
        self.lbl_pctrl_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_pctrl_warn_text, stretch=1)
        slots_body_lay.addWidget(self.pctrl_warn_box)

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
            slot_card = QFrame(slots_body)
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

        slots_body_lay.addLayout(slots_grid)

        pc_layout.addWidget(slots_body)

        # Hairline divider above Motion Sensitivity row
        div_sens_wrap = QHBoxLayout()
        div_sens_wrap.setContentsMargins(16, 0, 16, 0)
        self.pctrl_sens_divider = QFrame(self.phone_ctrl_connected_card)
        self.pctrl_sens_divider.setFixedHeight(1)
        div_sens_wrap.addWidget(self.pctrl_sens_divider)
        pc_layout.addLayout(div_sens_wrap)

        # Motion Sensitivity Row (Gentle | Standard | High synced with cb_pctrl_sens)
        row_pctrl_sens = SettingRow(
            "Motion Sensitivity",
            "How strongly hand movements register",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.phone_ctrl_connected_card,
        )
        self.seg_pctrl_sens = SegmentedControl(
            ["Gentle", "Standard", "High"],
            tooltips=[
                "Gentle — Smoother moves (0.85×)",
                "Standard (Recommended) — Balanced response (1.0×)",
                "High — Fast & energetic response (1.25×)",
            ],
            font_heading=self.font_heading,
            parent=row_pctrl_sens,
        )
        # Map segment order [Gentle(0), Standard(1), High(2)] -> combo indices [2, 0, 1]
        self.cb_pctrl_sens = SyncedHiddenCombo(
            self.seg_pctrl_sens,
            seg_to_combo=[2, 0, 1],
            parent=self.phone_ctrl_connected_card,
        )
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
        self.seg_pctrl_sens.indexChanged.connect(
            lambda seg_i: self.cb_pctrl_sens.setCurrentIndex(self.cb_pctrl_sens.segment_index_to_combo(seg_i))
        )
        row_pctrl_sens.control_layout.addWidget(self.seg_pctrl_sens)
        self._pctrl_theme_widgets.extend([row_pctrl_sens, self.seg_pctrl_sens])
        pc_layout.addWidget(row_pctrl_sens)

        layout.addWidget(self.phone_ctrl_connected_card)
        layout.addStretch()

        # =====================================================================
        # 2. CENTERED QR PAIRING MODAL DIALOG (Clean QR-only — no URL clutter)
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
        self.pctrl_qr_dialog.setMinimumWidth(450)
        self.pctrl_qr_dialog.setMaximumWidth(520)
        self.pctrl_qr_dialog.setObjectName("phoneCtrlQrDialog")

        dlg_lay = QVBoxLayout(self.pctrl_qr_dialog)
        dlg_lay.setContentsMargins(0, 0, 0, 14)
        dlg_lay.setSpacing(0)

        hdr_dlg = CardSectionHeader(
            "Add Player",
            "Scan with your phone on the same Wi-Fi",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.pctrl_qr_dialog,
        )
        self.lbl_pctrl_dlg_title = hdr_dlg.lbl_title
        self._pctrl_theme_widgets.append(hdr_dlg)
        dlg_lay.addWidget(hdr_dlg)

        # QR + Steps Zone
        qr_body = QWidget(self.pctrl_qr_dialog)
        qr_row = QHBoxLayout(qr_body)
        qr_row.setContentsMargins(18, 16, 18, 14)
        qr_row.setSpacing(20)

        qr_left_col = QVBoxLayout()
        qr_left_col.setSpacing(6)
        qr_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.pctrl_qr_frame_box = QFrame(qr_body)
        self.pctrl_qr_frame_box.setFixedSize(172, 172)
        qr_box_layout = QVBoxLayout(self.pctrl_qr_frame_box)
        qr_box_layout.setContentsMargins(8, 8, 8, 8)
        qr_box_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_pctrl_qr = QLabel("Starting...", self.pctrl_qr_frame_box)
        self.lbl_pctrl_qr.setFixedSize(154, 154)
        self.lbl_pctrl_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_pctrl_qr.setStyleSheet("background: transparent; border: none; color: #1E293B; font-size: 11px;")
        qr_box_layout.addWidget(self.lbl_pctrl_qr)
        qr_left_col.addWidget(self.pctrl_qr_frame_box)

        self.lbl_pctrl_qr_caption = QLabel("Scan with your phone", qr_body)
        self.lbl_pctrl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_left_col.addWidget(self.lbl_pctrl_qr_caption)
        qr_row.addLayout(qr_left_col)

        instr_col = QVBoxLayout()
        instr_col.setSpacing(10)

        self.lbl_pctrl_qr_hdr = QLabel("How to Connect", qr_body)
        instr_col.addWidget(self.lbl_pctrl_qr_hdr)

        self.lbl_pctrl_steps = QLabel(
            "<div style='line-height: 155%;'>"
            "<b>1.</b> Join the same Wi-Fi as this PC.<br>"
            "<b>2.</b> Scan the QR Code to take the next open slot.<br>"
            "<b>3.</b> Tap <b>Advanced → Proceed</b> if asked, then allow Motion Sensors."
            "</div>",
            qr_body,
        )
        self.lbl_pctrl_steps.setWordWrap(True)
        instr_col.addWidget(self.lbl_pctrl_steps)
        instr_col.addStretch()

        qr_btn_row = QHBoxLayout()
        qr_btn_row.setSpacing(8)
        self.btn_refresh_pctrl_qr = QPushButton("  New QR Code", qr_body)
        self.btn_refresh_pctrl_qr.setProperty("class", "btn_secondary")
        self.btn_refresh_pctrl_qr.setFixedHeight(32)
        self.btn_refresh_pctrl_qr.setIcon(getattr(self, "icon_reload", QIcon()))
        self.btn_refresh_pctrl_qr.setIconSize(QSize(13, 13))
        self.btn_refresh_pctrl_qr.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_pctrl_qr.setToolTip("Generate a fresh QR Code and reset all player slots")
        self.btn_refresh_pctrl_qr.clicked.connect(self._regenerate_phone_ctrl_qr)
        qr_btn_row.addWidget(self.btn_refresh_pctrl_qr)
        qr_btn_row.addStretch()
        instr_col.addLayout(qr_btn_row)

        qr_row.addLayout(instr_col, stretch=1)
        dlg_lay.addWidget(qr_body)

        # Hairline divider + compact network controls
        net_div_wrap = QHBoxLayout()
        net_div_wrap.setContentsMargins(16, 0, 16, 0)
        self.pctrl_dlg_net_divider = QFrame(self.pctrl_qr_dialog)
        self.pctrl_dlg_net_divider.setFixedHeight(1)
        net_div_wrap.addWidget(self.pctrl_dlg_net_divider)
        dlg_lay.addLayout(net_div_wrap)

        net_footer = QWidget(self.pctrl_qr_dialog)
        net_lay = QVBoxLayout(net_footer)
        net_lay.setContentsMargins(18, 10, 18, 10)
        net_lay.setSpacing(7)

        self.lbl_pctrl_net_help = QLabel(
            "<b>Can't connect?</b> Switch network adapter or allow Windows Firewall.",
            net_footer,
        )
        self.lbl_pctrl_net_help.setWordWrap(True)
        net_lay.addWidget(self.lbl_pctrl_net_help)

        net_bar = QHBoxLayout()
        net_bar.setSpacing(8)

        self.cb_pctrl_ip = QComboBox(net_footer)
        self.cb_pctrl_ip.setFixedHeight(30)
        self.cb_pctrl_ip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_pctrl_ip.setMinimumContentsLength(14)
        self.cb_pctrl_ip.setMinimumWidth(140)
        self.cb_pctrl_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cb_pctrl_ip.view().setMinimumWidth(280)
        self.cb_pctrl_ip.setToolTip("Select your PC's Wi-Fi or Ethernet address")
        self.cb_pctrl_ip.currentIndexChanged.connect(self._on_phone_ctrl_ip_changed)
        net_bar.addWidget(self.cb_pctrl_ip, stretch=1)

        self.btn_pctrl_firewall = QPushButton("Allow Firewall", net_footer)
        self.btn_pctrl_firewall.setProperty("class", "btn_secondary")
        self.btn_pctrl_firewall.setFixedHeight(30)
        self.btn_pctrl_firewall.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_pctrl_firewall.setToolTip("Allow Phone Controller through Windows Firewall")
        self.btn_pctrl_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pctrl_firewall.clicked.connect(self._allow_phone_ctrl_firewall)
        net_bar.addWidget(self.btn_pctrl_firewall)

        net_lay.addLayout(net_bar)
        dlg_lay.addWidget(net_footer)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(18, 4, 18, 0)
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
        for widget in getattr(self, "_pctrl_theme_widgets", []):
            widget.refresh_theme()
        for attr in ("pctrl_sens_divider", "pctrl_dlg_net_divider", "pctrl_inline_net_divider"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")
        for attr in ("btn_refresh_pctrl_qr", "btn_refresh_pctrl_inline_qr"):
            if hasattr(self, attr):
                getattr(self, attr).setIcon(getattr(self, "icon_reload", QIcon()))
        if hasattr(self, "pctrl_qr_dialog"):
            self.pctrl_qr_dialog.setStyleSheet(f"""
                QDialog#phoneCtrlQrDialog {{
                    background-color: {PALETTE["bg_card"]};
                    color: {PALETTE["text_main"]};
                }}
            """)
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
        for attr in ("pctrl_qr_frame_box", "pctrl_inline_qr_frame_box"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(f"""
                QFrame {{
                    background-color: #FFFFFF;
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 14px;
                }}
            """)
        for attr in ("lbl_pctrl_qr_caption", "lbl_pctrl_inline_qr_caption"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_dim']}; background: transparent; border: none;"
                )
        for attr in ("lbl_pctrl_qr_hdr", "lbl_pctrl_inline_qr_hdr"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
                )
        for attr in ("lbl_pctrl_steps", "lbl_pctrl_inline_steps"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
                )
        for attr in ("lbl_pctrl_net_help", "lbl_pctrl_inline_net_help"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
                )
        if hasattr(self, "pctrl_warn_box"):
            self.pctrl_warn_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["status_warn_bg"]};
                    border: 1px solid {PALETTE["status_warn_border"]};
                    border-radius: 10px;
                }}
            """)
        if hasattr(self, "lbl_pctrl_warn_icon"):
            self.lbl_pctrl_warn_icon.setStyleSheet(
                f"font-size: 10.5px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
                f"background-color: {PALETTE['status_warn']}; border-radius: 9px; border: none;"
            )
        if hasattr(self, "lbl_pctrl_warn_text"):
            self.lbl_pctrl_warn_text.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
                f"color: {'#FCD34D' if dark else '#92400E'}; background: transparent; border: none;"
            )
        if hasattr(self, "_refresh_phone_ctrl_firewall_button"):
            self._refresh_phone_ctrl_firewall_button()
        if hasattr(self, "_update_phone_ctrl_status"):
            try:
                self._update_phone_ctrl_status()
            except Exception:
                pass
