"""
Declarative Qt 6 Page 3 Builder: DualShock 4 Controller Settings.
Constructs the caution banner, Permissive Discovery toggle, disconnected balloon,
and connected controller hardware + PlayStation Move (ZCM2) Emulator block (ds4_info_frame).
"""
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPixmap, QPainter, QPainterPath, QPen, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFrame
)

from assets import ICON_DS4_GRIP_GUIDE_PATH
from ui.theme import PALETTE, is_dark_mode
from ui.widgets import SettingBlock


def _load_rounded_grip_pixmap(width: int = 196, height: int = 128, radius: float = 8.0) -> QPixmap:
    """Loads the HiDPI DualShock 4 grip guide illustration clipped to smooth rounded corners."""
    dpr = 2
    pw, ph = width * dpr, height * dpr
    canvas = QPixmap(pw, ph)
    canvas.fill(Qt.GlobalColor.transparent)

    if ICON_DS4_GRIP_GUIDE_PATH and ICON_DS4_GRIP_GUIDE_PATH.exists():
        src = QPixmap(str(ICON_DS4_GRIP_GUIDE_PATH))
        if not src.isNull():
            scaled = src.scaled(
                pw,
                ph,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = max(0, (scaled.width() - pw) // 2)
            sy = max(0, (scaled.height() - ph) // 2)
            cropped = scaled.copy(sx, sy, pw, ph)

            painter = QPainter(canvas)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            path = QPainterPath()
            path.addRoundedRect(QRectF(0.5, 0.5, pw - 1.0, ph - 1.0), radius * dpr, radius * dpr)
            painter.setClipPath(path)
            painter.drawPixmap(0, 0, cropped)

            painter.setClipping(False)
            painter.setPen(QPen(QColor("#CBD5E1"), 1.0 * dpr))
            painter.drawPath(path)
            painter.end()

    canvas.setDevicePixelRatio(float(dpr))
    return canvas


class UIDS4PageMixin:
    """Declarative builder for Page 3 (DualShock 4 Controller Settings)."""

    def _build_ds4_view(self):
        """Constructs Page 3: DualShock 4 Controller & PlayStation Move Emulator Settings."""
        self.page_ds4 = QWidget()
        layout = QVBoxLayout(self.page_ds4)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        ds4_card = QFrame(self.page_ds4)
        ds4_card.setProperty("class", "card")
        ds4_layout = QVBoxLayout(ds4_card)
        ds4_layout.setContentsMargins(16, 16, 16, 16)
        ds4_layout.setSpacing(12)

        self.lbl_ds4_title = QLabel("DualShock® 4 Controller", ds4_card)
        ds4_layout.addWidget(self.lbl_ds4_title)

        self.lbl_ds4_sub = QLabel(
            "Use your DualShock 4 as a wireless motion controller to dance — no camera required.",
            ds4_card,
        )
        ds4_layout.addWidget(self.lbl_ds4_sub)

        # Warning Callout Box
        self.ds4_warn_box = QFrame(ds4_card)
        warn_layout = QHBoxLayout(self.ds4_warn_box)
        warn_layout.setContentsMargins(14, 11, 14, 11)
        warn_layout.setSpacing(10)

        self.lbl_ds4_warn_icon = QLabel("!", self.ds4_warn_box)
        self.lbl_ds4_warn_icon.setFixedSize(20, 20)
        self.lbl_ds4_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_ds4_warn_icon, alignment=Qt.AlignmentFlag.AlignTop)

        self.lbl_ds4_warn_text = QLabel(
            "Play safely: DualShock 4 motion play is experimental. Hold the controller firmly and make sure there is clear space around you before dancing.",
            self.ds4_warn_box,
        )
        self.lbl_ds4_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_ds4_warn_text, stretch=1)
        ds4_layout.addWidget(self.ds4_warn_box)

        # Permissive Mode Toggle
        self.ds4_perm_box = QFrame(ds4_card)
        perm_layout = QHBoxLayout(self.ds4_perm_box)
        perm_layout.setContentsMargins(14, 10, 14, 10)
        perm_layout.setSpacing(10)

        self.chk_ds4_permissive = QCheckBox("Allow third-party && compatible PS4 controllers", self.ds4_perm_box)
        self.chk_ds4_permissive.setChecked(bool(self.cfg.get("ds4_permissive_mode", True)))
        self.chk_ds4_permissive.setToolTip(
            "Also detect licensed and third-party PS4-style controllers (Hori, Nacon, Razer, Scuf, and replicas)."
        )
        self.chk_ds4_permissive.stateChanged.connect(self._on_ds4_permissive_changed)
        perm_layout.addWidget(self.chk_ds4_permissive)
        perm_layout.addStretch()
        ds4_layout.addWidget(self.ds4_perm_box)

        # =====================================================================
        # Disconnected Balloon (Identical structure to Webcam & PS Camera)
        # =====================================================================
        self.ds4_disconnected_box = QWidget(ds4_card)
        ds4_disc_layout = QVBoxLayout(self.ds4_disconnected_box)
        ds4_disc_layout.setContentsMargins(0, 0, 0, 0)
        ds4_disc_layout.setSpacing(10)

        self.ds4_status_card = QFrame(self.ds4_disconnected_box)
        self.ds4_status_card.setProperty("class", "status_balloon")
        card_layout = QHBoxLayout(self.ds4_status_card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(14)

        self.lbl_ds4_icon = QLabel(self.ds4_status_card)
        self.lbl_ds4_icon.setPixmap(self.pix_status_err)
        self.lbl_ds4_icon.setFixedSize(38, 38)
        self.lbl_ds4_icon.setStyleSheet("background: transparent; border: none;")
        card_layout.addWidget(self.lbl_ds4_icon)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.lbl_ds4_conn_title = QLabel("DualShock® 4 not connected", self.ds4_status_card)
        self.lbl_ds4_conn_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_ds4_conn_info = QLabel("Connect via USB cable or pair in Windows Bluetooth settings.", self.ds4_status_card)
        self.lbl_ds4_conn_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        text_col.addWidget(self.lbl_ds4_conn_title)
        text_col.addWidget(self.lbl_ds4_conn_info)
        card_layout.addLayout(text_col, stretch=1)
        ds4_disc_layout.addWidget(self.ds4_status_card)

        self.btn_refresh_ds4 = QPushButton("Search for Controllers", self.ds4_disconnected_box)
        self.btn_refresh_ds4.setProperty("class", "btn_balloon_action")
        self.btn_refresh_ds4.setFixedHeight(42)
        self.btn_refresh_ds4.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_ds4.clicked.connect(self._reconnect_ds4)
        ds4_disc_layout.addWidget(self.btn_refresh_ds4)

        ds4_layout.addWidget(self.ds4_disconnected_box)

        # =====================================================================
        # Connected Controller View (Shown ONLY when a DualShock 4 is connected)
        # =====================================================================
        self.ds4_info_frame = QWidget(ds4_card)
        ds4_info_layout = QVBoxLayout(self.ds4_info_frame)
        ds4_info_layout.setContentsMargins(0, 0, 0, 0)
        ds4_info_layout.setSpacing(10)

        # Block 1: Active Controller Device & Refresh
        block_ds4_dev = SettingBlock(
            "Connected Controller",
            "Active wireless or USB controller",
            object_name="settingBlockDs4Dev",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=90,
            parent=self.ds4_info_frame,
        )
        ds4_dev_layout = block_ds4_dev.content_layout

        dev_ctrl_row = QHBoxLayout()
        dev_ctrl_row.setContentsMargins(0, 0, 0, 0)
        dev_ctrl_row.setSpacing(8)

        self.ds4_status_box = QFrame(block_ds4_dev)
        self.ds4_status_box.setFixedHeight(32)
        st_box_layout = QHBoxLayout(self.ds4_status_box)
        st_box_layout.setContentsMargins(6, 0, 6, 0)

        self.lbl_ds4_status = QLabel("Status: Controller Connected", self.ds4_status_box)
        st_box_layout.addWidget(self.lbl_ds4_status)
        dev_ctrl_row.addWidget(self.ds4_status_box, stretch=1)

        self.btn_refresh_ds4_icon = self._create_reload_button(
            block_ds4_dev,
            "Reconnect / Rescan Controller",
            self._reconnect_ds4,
        )
        dev_ctrl_row.addWidget(self.btn_refresh_ds4_icon)
        ds4_dev_layout.addLayout(dev_ctrl_row)

        ds4_info_layout.addWidget(block_ds4_dev)

        # Block 2: Side-by-side Blocks for Tracked Hand & Sensitivity
        row_settings = QHBoxLayout()
        row_settings.setSpacing(10)

        block_hand = SettingBlock(
            "Dance Hand",
            "Which hand holds the controller",
            object_name="settingBlockDs4Hand",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.ds4_info_frame,
        )
        hand_layout = block_hand.content_layout

        self.cb_ds4_hand = QComboBox(block_hand)
        self.cb_ds4_hand.setFixedHeight(32)
        self.cb_ds4_hand.addItem("Right Hand (Recommended)")
        self.cb_ds4_hand.addItem("Left Hand")
        current_hand = self.cfg.get("ds4_hand", "right").lower()
        self.cb_ds4_hand.setCurrentIndex(0 if current_hand == "right" else 1)
        self.cb_ds4_hand.currentIndexChanged.connect(self._on_ds4_hand_changed)
        hand_layout.addWidget(self.cb_ds4_hand)
        row_settings.addWidget(block_hand, stretch=1)

        block_sens = SettingBlock(
            "Motion Sensitivity",
            "How strongly your moves register",
            object_name="settingBlockDs4Sens",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.ds4_info_frame,
        )
        sens_layout = block_sens.content_layout

        self.cb_ds4_sens = QComboBox(block_sens)
        self.cb_ds4_sens.setFixedHeight(32)
        self.cb_ds4_sens.addItem("Standard (Recommended)")
        self.cb_ds4_sens.addItem("High (Fast & Energetic)")
        self.cb_ds4_sens.addItem("Gentle (Smoother Moves)")
        current_sens = float(self.cfg.get("ds4_sensitivity", 1.0))
        if abs(current_sens - 1.25) < 0.05:
            self.cb_ds4_sens.setCurrentIndex(1)
        elif abs(current_sens - 0.85) < 0.05:
            self.cb_ds4_sens.setCurrentIndex(2)
        else:
            self.cb_ds4_sens.setCurrentIndex(0)
        self.cb_ds4_sens.currentIndexChanged.connect(self._on_ds4_sens_changed)
        sens_layout.addWidget(self.cb_ds4_sens)
        row_settings.addWidget(block_sens, stretch=1)

        ds4_info_layout.addLayout(row_settings)

        # Block 3: Quick Action Buttons (Rumble, Reconnect)
        actions_row = QHBoxLayout()
        actions_row.setSpacing(10)

        self.btn_ds4_rumble = QPushButton("Test Rumble Vibration", self.ds4_info_frame)
        self.btn_ds4_rumble.setFixedHeight(36)
        self.btn_ds4_rumble.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ds4_rumble.clicked.connect(self._test_ds4_rumble)

        self.btn_ds4_reconnect = QPushButton("Reconnect Controller", self.ds4_info_frame)
        self.btn_ds4_reconnect.setFixedHeight(36)
        self.btn_ds4_reconnect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ds4_reconnect.clicked.connect(self._reconnect_ds4)

        actions_row.addWidget(self.btn_ds4_rumble)
        actions_row.addWidget(self.btn_ds4_reconnect)
        actions_row.addStretch()
        ds4_info_layout.addLayout(actions_row)

        # Hidden Telemetry Readout (kept for backward compatibility)
        self.lbl_ds4_accel = QLabel("", self.ds4_info_frame)
        self.lbl_ds4_accel.setVisible(False)
        ds4_info_layout.addWidget(self.lbl_ds4_accel)

        # =====================================================================
        # PlayStation Move (ZCM2) Native Emulator Block
        # Lives inside ds4_info_frame so it ONLY appears when a DS4 is connected.
        # =====================================================================
        self.psmove_bridge_box = QFrame(self.ds4_info_frame)
        self.psmove_bridge_box.setObjectName("settingBlockPSMoveBridge")
        pm_layout = QVBoxLayout(self.psmove_bridge_box)
        pm_layout.setContentsMargins(14, 12, 14, 12)
        pm_layout.setSpacing(8)

        self.lbl_pm_title = QLabel("Just Dance Motion Link", self.psmove_bridge_box)
        pm_layout.addWidget(self.lbl_pm_title)

        self.lbl_ds4_pm_desc = QLabel(
            "Connects your DualShock 4 directly to Just Dance as a PlayStation Move controller, with menu buttons, matching Light Bar color, and vibration on Gold Moves.",
            self.psmove_bridge_box,
        )
        self.lbl_ds4_pm_desc.setWordWrap(True)
        pm_layout.addWidget(self.lbl_ds4_pm_desc)

        # Status badge container with live sphere color swatch
        self.pm_status_box = QFrame(self.psmove_bridge_box)
        self.pm_status_box.setFixedHeight(32)
        pm_st_layout = QHBoxLayout(self.pm_status_box)
        pm_st_layout.setContentsMargins(8, 0, 8, 0)
        pm_st_layout.setSpacing(8)

        self.lbl_psmove_swatch = QLabel("", self.pm_status_box)
        self.lbl_psmove_swatch.setFixedSize(12, 12)
        self.lbl_psmove_swatch.setStyleSheet(
            "background-color: #00439C; border: 1px solid #CBD5E1; border-radius: 6px;"
        )
        pm_st_layout.addWidget(self.lbl_psmove_swatch)

        self.lbl_ds4_pm_status = QLabel("Status: Ready (Start controller session to connect to Just Dance)", self.pm_status_box)
        pm_st_layout.addWidget(self.lbl_ds4_pm_status, stretch=1)
        pm_layout.addWidget(self.pm_status_box)

        # Light Bar & Rumble Sync checkbox
        self.chk_ds4_sync_lightbar = QCheckBox(
            "Sync DualShock 4 Light Bar && Rumble with Just Dance Player Color",
            self.psmove_bridge_box,
        )
        self.chk_ds4_sync_lightbar.setChecked(bool(self.cfg.get("ds4_sync_lightbar", True)))
        self.chk_ds4_sync_lightbar.stateChanged.connect(self._on_ds4_sync_lightbar_changed)
        pm_layout.addWidget(self.chk_ds4_sync_lightbar)

        # Compact button map reference
        self.lbl_btn_map = QLabel(
            "Buttons: R2 = Trigger (T)  •  Cross / R1 = Move (Confirm)  •  Circle = Back  •  Options = Start  •  PS = Menu",
            self.psmove_bridge_box,
        )
        self.lbl_btn_map.setWordWrap(True)
        pm_layout.addWidget(self.lbl_btn_map)

        ds4_info_layout.addWidget(self.psmove_bridge_box)

        ds4_layout.addWidget(self.ds4_info_frame)

        # =====================================================================
        # How to Hold Your DualShock 4 — Visual Grip Guide Card (Always visible)
        # =====================================================================
        self.ds4_grip_guide_box = QFrame(ds4_card)
        self.ds4_grip_guide_box.setObjectName("settingBlockDs4GripGuide")
        grip_layout = QHBoxLayout(self.ds4_grip_guide_box)
        grip_layout.setContentsMargins(12, 12, 14, 12)
        grip_layout.setSpacing(14)

        self.lbl_ds4_grip_img = QLabel(self.ds4_grip_guide_box)
        self.lbl_ds4_grip_img.setFixedSize(196, 128)
        self.lbl_ds4_grip_img.setPixmap(_load_rounded_grip_pixmap(196, 128, radius=10.0))
        self.lbl_ds4_grip_img.setStyleSheet("background: transparent; border: none;")
        grip_layout.addWidget(self.lbl_ds4_grip_img, alignment=Qt.AlignmentFlag.AlignVCenter)

        grip_text_col = QVBoxLayout()
        grip_text_col.setContentsMargins(0, 2, 0, 2)
        grip_text_col.setSpacing(6)

        self.lbl_grip_title = QLabel("How to Hold Your Controller", self.ds4_grip_guide_box)
        grip_text_col.addWidget(self.lbl_grip_title)

        self.lbl_grip_body = QLabel(
            "Hold the controller upright like a wand — buttons facing up, fingers wrapped around the touchpad, and your thumb resting along the side.",
            self.ds4_grip_guide_box,
        )
        self.lbl_grip_body.setWordWrap(True)
        grip_text_col.addWidget(self.lbl_grip_body)

        self.lbl_grip_tip = QLabel(
            "Tip: Keep a firm grip while dancing. Use R2 as the trigger and Cross / R1 to confirm in menus.",
            self.ds4_grip_guide_box,
        )
        self.lbl_grip_tip.setWordWrap(True)
        grip_text_col.addWidget(self.lbl_grip_tip)
        grip_text_col.addStretch()

        grip_layout.addLayout(grip_text_col, stretch=1)
        ds4_layout.addWidget(self.ds4_grip_guide_box)

        # Initial visibility: disconnected balloon shown, details & PS Move Emulator hidden until connected
        self.ds4_disconnected_box.setVisible(True)
        self.ds4_info_frame.setVisible(False)
        layout.addWidget(ds4_card)
        layout.addStretch()

        self.scroll_ds4 = self._create_scroll_page(self.page_ds4)
        self.stacked_view.addWidget(self.scroll_ds4)
        self._refresh_ds4_page_theme()
        self._update_device_readout()

    def _refresh_ds4_page_theme(self) -> None:
        """Refreshes inline colors, cards, badges, and buttons on the DualShock 4 page from PALETTE."""
        dark = is_dark_mode()
        if hasattr(self, "lbl_ds4_title"):
            self.lbl_ds4_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ds4_sub"):
            self.lbl_ds4_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "ds4_warn_box"):
            self.ds4_warn_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["status_warn_bg"]};
                    border: 1px solid {PALETTE["status_warn_border"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "lbl_ds4_warn_icon"):
            self.lbl_ds4_warn_icon.setStyleSheet(
                f"font-size: 11px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
                f"background-color: {PALETTE['status_warn']}; border-radius: 10px; border: none;"
            )
        if hasattr(self, "lbl_ds4_warn_text"):
            self.lbl_ds4_warn_text.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
                f"color: {'#FCD34D' if dark else '#92400E'}; background: transparent; border: none;"
            )
        if hasattr(self, "ds4_perm_box"):
            self.ds4_perm_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 11px;
                }}
            """)
        if hasattr(self, "lbl_ds4_icon"):
            self.lbl_ds4_icon.setPixmap(self.pix_status_err)
        if hasattr(self, "lbl_ds4_conn_title"):
            self.lbl_ds4_conn_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ds4_conn_info"):
            self.lbl_ds4_conn_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        status_pill_css = f"""
            QFrame {{
                background-color: {PALETTE["input_bg"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 6px;
                padding: 0px 8px;
            }}
        """
        for attr in ("ds4_status_box", "pm_status_box"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(status_pill_css)
        if hasattr(self, "lbl_ds4_status"):
            self.lbl_ds4_status.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
        if hasattr(self, "btn_ds4_rumble"):
            self.btn_ds4_rumble.setStyleSheet(f"""
                QPushButton {{
                    background-color: {PALETTE["bg_card"]};
                    color: {PALETTE["ps_blue"]};
                    font-family: '{self.font_heading}', sans-serif;
                    font-size: 11px;
                    font-weight: bold;
                    border: 1px solid {PALETTE["tab_gray_border"]};
                    border-radius: 6px;
                    padding: 6px 16px;
                }}
                QPushButton:hover {{
                    border-color: {PALETTE["ps_blue"]};
                    background-color: {PALETTE["bg_card_hover"]};
                }}
            """)
        if hasattr(self, "btn_ds4_reconnect"):
            self.btn_ds4_reconnect.setStyleSheet(f"""
                QPushButton {{
                    background-color: {PALETTE["bg_card"]};
                    color: {PALETTE["text_main"]};
                    font-family: '{self.font_heading}', sans-serif;
                    font-size: 11px;
                    font-weight: bold;
                    border: 1px solid {PALETTE["tab_gray_border"]};
                    border-radius: 6px;
                    padding: 6px 16px;
                }}
                QPushButton:hover {{
                    border-color: {PALETTE["ps_blue"]};
                    background-color: {PALETTE["bg_card_hover"]};
                }}
            """)
        for obj_name, attr in (
            ("settingBlockPSMoveBridge", "psmove_bridge_box"),
            ("settingBlockDs4GripGuide", "ds4_grip_guide_box"),
        ):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(f"""
                    QFrame#{obj_name} {{
                        background-color: {PALETTE["bg_card_subtle"]};
                        border: 1px solid {PALETTE["border_subtle"]};
                        border-radius: 12px;
                    }}
                    QFrame#{obj_name}:hover {{
                        background-color: {PALETTE["bg_card_hover"]};
                        border-color: {PALETTE["input_border"]};
                    }}
                """)
        for attr in ("lbl_pm_title", "lbl_grip_title"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
                )
        for attr in ("lbl_ds4_pm_desc", "lbl_grip_body"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(
                    f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
                )
        if hasattr(self, "lbl_ds4_pm_status"):
            self.lbl_ds4_pm_status.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_btn_map"):
            self.lbl_btn_map.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_grip_tip"):
            self.lbl_grip_tip.setStyleSheet(f"""
                QLabel {{
                    font-family: '{self.font_body}';
                    font-size: 10.5px;
                    font-weight: 500;
                    color: {PALETTE["ps_blue"]};
                    background-color: {PALETTE["ps_blue_tint"]};
                    border: 1px solid {PALETTE["spec_badge_border"]};
                    border-radius: 8px;
                    padding: 6px 10px;
                }}
            """)
