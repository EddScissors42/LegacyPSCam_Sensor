"""
Declarative Qt 6 Page 3 Builder: DualShock 4 Controller Settings.
Constructs the modernized grouped DualShock 4 card (caution strip, disconnected state,
connected grouped settings rows for device, motion sensitivity, light bar/vibration,
third-party controllers toggle) and the How to Hold grip guide card.
"""
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPixmap, QPainter, QPainterPath, QPen, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame
)

from assets import ICON_DS4_GRIP_GUIDE_PATH, ICON_USB_PATH
from ui.icons import tint_rgba_image_pil
from ui.theme import PALETTE, is_dark_mode
from ui.widgets import (
    CardSectionHeader, SettingRow, SegmentedControl, ToggleSwitch, SyncedHiddenCombo, pil_to_qpixmap
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 82, 180)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _build_ds4_conn_icon(kind: str, color_hex: str, size: int = 15) -> QPixmap:
    """
    Returns a crisp HiDPI (2x) 15x15 icon for the DS4 connection transport:
    - 'usb': tinted from assets/icons/usb.png
    - 'bluetooth': vector Bluetooth rune drawn with anti-aliased QPainter
    """
    dpr = 2
    px = size * dpr
    if kind == "usb" and ICON_USB_PATH and ICON_USB_PATH.exists():
        tinted = tint_rgba_image_pil(ICON_USB_PATH, color_rgb=_hex_to_rgb(color_hex))
        if tinted is not None:
            from PIL import Image
            resized = tinted.resize((px, px), Image.Resampling.LANCZOS)
            return pil_to_qpixmap(resized, dpr=float(dpr))

    # Crisp vector Bluetooth rune (also used as fallback)
    canvas = QPixmap(px, px)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color_hex), 1.65 * dpr, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    cx = px * 0.50
    top_y = px * 0.14
    bot_y = px * 0.86
    right_x = px * 0.76
    left_x = px * 0.24
    upper_y = px * 0.32
    lower_y = px * 0.68

    path = QPainterPath()
    path.moveTo(QPointF(left_x, upper_y))
    path.lineTo(QPointF(right_x, lower_y))
    path.lineTo(QPointF(cx, bot_y))
    path.lineTo(QPointF(cx, top_y))
    path.lineTo(QPointF(right_x, upper_y))
    path.lineTo(QPointF(left_x, lower_y))
    painter.drawPath(path)
    painter.end()

    canvas.setDevicePixelRatio(float(dpr))
    return canvas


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

        self._ds4_theme_widgets = []

        # =====================================================================
        # 1. MAIN DUALSHOCK 4 CARD
        # =====================================================================
        ds4_card = QFrame(self.page_ds4)
        ds4_card.setProperty("class", "card")
        ds4_layout = QVBoxLayout(ds4_card)
        ds4_layout.setContentsMargins(0, 0, 0, 4)
        ds4_layout.setSpacing(0)

        hdr_ds4 = CardSectionHeader(
            "DualShock® 4",
            "Wireless or USB motion controller for Just Dance",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=ds4_card,
        )
        self.lbl_ds4_title = hdr_ds4.lbl_title
        self.lbl_ds4_sub = hdr_ds4.lbl_subtitle
        self._ds4_theme_widgets.append(hdr_ds4)
        ds4_layout.addWidget(hdr_ds4)

        # Compact Safety Caution Strip
        warn_wrap = QWidget(ds4_card)
        warn_wrap_lay = QVBoxLayout(warn_wrap)
        warn_wrap_lay.setContentsMargins(16, 12, 16, 8)
        warn_wrap_lay.setSpacing(0)

        self.ds4_warn_box = QFrame(warn_wrap)
        warn_layout = QHBoxLayout(self.ds4_warn_box)
        warn_layout.setContentsMargins(12, 8, 12, 8)
        warn_layout.setSpacing(9)

        self.lbl_ds4_warn_icon = QLabel("!", self.ds4_warn_box)
        self.lbl_ds4_warn_icon.setFixedSize(18, 18)
        self.lbl_ds4_warn_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        warn_layout.addWidget(self.lbl_ds4_warn_icon, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.lbl_ds4_warn_text = QLabel(
            "Hold the controller firmly and keep clear space around you while dancing.",
            self.ds4_warn_box,
        )
        self.lbl_ds4_warn_text.setWordWrap(True)
        warn_layout.addWidget(self.lbl_ds4_warn_text, stretch=1)
        warn_wrap_lay.addWidget(self.ds4_warn_box)
        ds4_layout.addWidget(warn_wrap)

        # =====================================================================
        # Disconnected View (Clean inline status + Search button)
        # =====================================================================
        self.ds4_disconnected_box = QWidget(ds4_card)
        ds4_disc_layout = QVBoxLayout(self.ds4_disconnected_box)
        ds4_disc_layout.setContentsMargins(16, 4, 16, 12)
        ds4_disc_layout.setSpacing(10)

        self.ds4_status_card = QFrame(self.ds4_disconnected_box)
        self.ds4_status_card.setProperty("class", "status_balloon")
        card_layout = QHBoxLayout(self.ds4_status_card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(12)

        self.lbl_ds4_icon = QLabel(self.ds4_status_card)
        self.lbl_ds4_icon.setPixmap(self.pix_status_err)
        self.lbl_ds4_icon.setFixedSize(34, 34)
        self.lbl_ds4_icon.setScaledContents(True)
        self.lbl_ds4_icon.setStyleSheet("background: transparent; border: none;")
        card_layout.addWidget(self.lbl_ds4_icon)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.lbl_ds4_conn_title = QLabel("DualShock® 4 not connected", self.ds4_status_card)
        self.lbl_ds4_conn_info = QLabel("Connect via USB cable or pair in Windows Bluetooth.", self.ds4_status_card)
        text_col.addWidget(self.lbl_ds4_conn_title)
        text_col.addWidget(self.lbl_ds4_conn_info)
        card_layout.addLayout(text_col, stretch=1)
        ds4_disc_layout.addWidget(self.ds4_status_card)

        self.btn_refresh_ds4 = QPushButton("Search for Controllers", self.ds4_disconnected_box)
        self.btn_refresh_ds4.setProperty("class", "btn_balloon_action")
        self.btn_refresh_ds4.setFixedHeight(40)
        self.btn_refresh_ds4.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_ds4.clicked.connect(self._reconnect_ds4)
        ds4_disc_layout.addWidget(self.btn_refresh_ds4)

        ds4_layout.addWidget(self.ds4_disconnected_box)

        # =====================================================================
        # Connected Controller Rows (Shown ONLY when a DualShock 4 is connected)
        # =====================================================================
        self.ds4_info_frame = QWidget(ds4_card)
        ds4_info_layout = QVBoxLayout(self.ds4_info_frame)
        ds4_info_layout.setContentsMargins(0, 0, 0, 0)
        ds4_info_layout.setSpacing(0)

        # Row 1: Connected Controller (Actions on right, connection icon + info on clean second line below)
        row_ds4_dev = SettingRow(
            "Controller",
            "",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.ds4_info_frame,
        )
        # Insert a clean second line directly under the "Controller" title for [USB/BT icon] + info
        dev_info_row = QHBoxLayout()
        dev_info_row.setContentsMargins(0, 2, 0, 0)
        dev_info_row.setSpacing(6)

        self._ds4_conn_icon_kind = "usb"
        self.lbl_ds4_conn_badge_icon = QLabel(row_ds4_dev)
        self.lbl_ds4_conn_badge_icon.setFixedSize(16, 16)
        self.lbl_ds4_conn_badge_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_ds4_conn_badge_icon.setStyleSheet("background: transparent; border: none;")
        dev_info_row.addWidget(self.lbl_ds4_conn_badge_icon, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.lbl_ds4_status = QLabel("DualShock 4", row_ds4_dev)
        self.lbl_ds4_status.setWordWrap(True)
        dev_info_row.addWidget(self.lbl_ds4_status, stretch=1)

        # Attach dev_info_row right under lbl_title inside SettingRow's left text column
        row_ds4_dev.lbl_title.parentWidget().layout().itemAt(0).layout().addLayout(dev_info_row)

        self.btn_ds4_rumble = QPushButton("Test Vibration", row_ds4_dev)
        self.btn_ds4_rumble.setProperty("class", "btn_secondary")
        self.btn_ds4_rumble.setFixedHeight(30)
        self.btn_ds4_rumble.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ds4_rumble.clicked.connect(self._test_ds4_rumble)
        row_ds4_dev.control_layout.addWidget(self.btn_ds4_rumble)

        self.btn_refresh_ds4_icon = self._create_reload_button(
            row_ds4_dev,
            "Reconnect / Rescan Controller",
            self._reconnect_ds4,
        )
        self.btn_ds4_reconnect = self.btn_refresh_ds4_icon
        row_ds4_dev.control_layout.addWidget(self.btn_refresh_ds4_icon)
        self._ds4_theme_widgets.append(row_ds4_dev)
        ds4_info_layout.addWidget(row_ds4_dev)

        # Hidden Telemetry Readout (kept for backward compatibility)
        self.lbl_ds4_accel = QLabel("", self.ds4_info_frame)
        self.lbl_ds4_accel.setVisible(False)
        ds4_info_layout.addWidget(self.lbl_ds4_accel)

        # Row 2: Motion Sensitivity (Gentle | Standard | High synced with cb_ds4_sens)
        row_ds4_sens = SettingRow(
            "Motion Sensitivity",
            "How strongly your moves register",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.ds4_info_frame,
        )
        self.seg_ds4_sens = SegmentedControl(
            ["Gentle", "Standard", "High"],
            tooltips=[
                "Gentle — Smoother moves (0.85×)",
                "Standard (Recommended) — Balanced response (1.0×)",
                "High — Fast & energetic response (1.25×)",
            ],
            font_heading=self.font_heading,
            parent=row_ds4_sens,
        )
        self.cb_ds4_sens = SyncedHiddenCombo(
            self.seg_ds4_sens,
            seg_to_combo=[2, 0, 1],
            parent=self.ds4_info_frame,
        )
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
        self.seg_ds4_sens.indexChanged.connect(
            lambda seg_i: self.cb_ds4_sens.setCurrentIndex(self.cb_ds4_sens.segment_index_to_combo(seg_i))
        )
        row_ds4_sens.control_layout.addWidget(self.seg_ds4_sens)
        self._ds4_theme_widgets.extend([row_ds4_sens, self.seg_ds4_sens])
        ds4_info_layout.addWidget(row_ds4_sens)

        # Row 3: Light Bar & Vibration Sync (clean toggle only — hidden legacy status handles preserved)
        row_ds4_lightbar = SettingRow(
            "Light Bar & Vibration",
            "Sync controller color and rumble with Just Dance",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.ds4_info_frame,
        )
        self.lbl_psmove_swatch = QLabel("", row_ds4_lightbar)
        self.lbl_psmove_swatch.setFixedSize(12, 12)
        self.lbl_psmove_swatch.setVisible(False)

        self.lbl_ds4_pm_status = QLabel("Status: Ready", row_ds4_lightbar)
        self.lbl_ds4_pm_status.setVisible(False)

        self.chk_ds4_sync_lightbar = ToggleSwitch("", row_ds4_lightbar)
        self.chk_ds4_sync_lightbar.setChecked(bool(self.cfg.get("ds4_sync_lightbar", True)))
        self.chk_ds4_sync_lightbar.stateChanged.connect(self._on_ds4_sync_lightbar_changed)
        row_ds4_lightbar.control_layout.addWidget(self.chk_ds4_sync_lightbar)
        self.psmove_bridge_box = row_ds4_lightbar
        self._ds4_theme_widgets.extend([row_ds4_lightbar, self.chk_ds4_sync_lightbar])
        ds4_info_layout.addWidget(row_ds4_lightbar)

        ds4_layout.addWidget(self.ds4_info_frame)

        # Row 4 (Always visible): Third-Party PS4 Controllers Toggle
        row_ds4_perm = SettingRow(
            "Third-Party Controllers",
            "Detect licensed and compatible PS4 controllers",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=ds4_card,
        )
        self.chk_ds4_permissive = ToggleSwitch("", row_ds4_perm)
        self.chk_ds4_permissive.setChecked(bool(self.cfg.get("ds4_permissive_mode", True)))
        self.chk_ds4_permissive.setToolTip(
            "Also detect Hori, Nacon, Razer, Scuf, and compatible PS4 controllers."
        )
        self.chk_ds4_permissive.stateChanged.connect(self._on_ds4_permissive_changed)
        row_ds4_perm.control_layout.addWidget(self.chk_ds4_permissive)
        self._ds4_theme_widgets.extend([row_ds4_perm, self.chk_ds4_permissive])
        ds4_layout.addWidget(row_ds4_perm)

        # Initial visibility: disconnected shown, connected rows hidden until controller found
        self.ds4_disconnected_box.setVisible(True)
        self.ds4_info_frame.setVisible(False)
        layout.addWidget(ds4_card)

        # =====================================================================
        # 2. HOW TO HOLD — SEPARATE CLEAN GUIDE CARD
        # =====================================================================
        self.ds4_grip_guide_box = QFrame(self.page_ds4)
        self.ds4_grip_guide_box.setProperty("class", "card")
        grip_outer = QVBoxLayout(self.ds4_grip_guide_box)
        grip_outer.setContentsMargins(0, 0, 0, 12)
        grip_outer.setSpacing(0)

        hdr_grip = CardSectionHeader(
            "How to Hold",
            "Best grip for accurate motion scoring",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.ds4_grip_guide_box,
        )
        self.lbl_grip_title = hdr_grip.lbl_title
        self._ds4_theme_widgets.append(hdr_grip)
        grip_outer.addWidget(hdr_grip)

        grip_body_wrap = QWidget(self.ds4_grip_guide_box)
        grip_layout = QHBoxLayout(grip_body_wrap)
        grip_layout.setContentsMargins(16, 12, 16, 2)
        grip_layout.setSpacing(16)

        self.lbl_ds4_grip_img = QLabel(grip_body_wrap)
        self.lbl_ds4_grip_img.setFixedSize(196, 128)
        self.lbl_ds4_grip_img.setPixmap(_load_rounded_grip_pixmap(196, 128, radius=10.0))
        self.lbl_ds4_grip_img.setStyleSheet("background: transparent; border: none;")
        grip_layout.addWidget(self.lbl_ds4_grip_img, alignment=Qt.AlignmentFlag.AlignVCenter)

        grip_text_col = QVBoxLayout()
        grip_text_col.setContentsMargins(0, 2, 0, 2)
        grip_text_col.setSpacing(8)

        self.lbl_grip_body = QLabel(
            "Hold the controller upright like a wand with the buttons facing up and your fingers wrapped firmly around the grip.",
            grip_body_wrap,
        )
        self.lbl_grip_body.setWordWrap(True)
        grip_text_col.addWidget(self.lbl_grip_body)

        self.lbl_grip_tip = QLabel(
            "Use the D-Pad to browse menus, Cross to select, and Circle to go back.",
            grip_body_wrap,
        )
        self.lbl_grip_tip.setWordWrap(True)
        grip_text_col.addWidget(self.lbl_grip_tip)
        grip_text_col.addStretch()

        grip_layout.addLayout(grip_text_col, stretch=1)
        grip_outer.addWidget(grip_body_wrap)
        layout.addWidget(self.ds4_grip_guide_box)

        layout.addStretch()

        self.scroll_ds4 = self._create_scroll_page(self.page_ds4)
        self.stacked_view.addWidget(self.scroll_ds4)
        self._refresh_ds4_page_theme()
        self._update_device_readout()

    def _refresh_ds4_page_theme(self) -> None:
        """Refreshes inline colors, headers, rows, and badges on the DualShock 4 page from PALETTE."""
        dark = is_dark_mode()
        for widget in getattr(self, "_ds4_theme_widgets", []):
            widget.refresh_theme()
        if hasattr(self, "ds4_warn_box"):
            self.ds4_warn_box.setStyleSheet(f"""
                QFrame {{
                    background-color: {PALETTE["status_warn_bg"]};
                    border: 1px solid {PALETTE["status_warn_border"]};
                    border-radius: 10px;
                }}
            """)
        if hasattr(self, "lbl_ds4_warn_icon"):
            self.lbl_ds4_warn_icon.setStyleSheet(
                f"font-size: 10.5px; font-weight: bold; color: {'#1C1917' if dark else '#FFFFFF'}; "
                f"background-color: {PALETTE['status_warn']}; border-radius: 9px; border: none;"
            )
        if hasattr(self, "lbl_ds4_warn_text"):
            self.lbl_ds4_warn_text.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 500; "
                f"color: {'#FCD34D' if dark else '#92400E'}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ds4_icon"):
            self.lbl_ds4_icon.setPixmap(self.pix_status_err)
        if hasattr(self, "lbl_ds4_conn_title"):
            self.lbl_ds4_conn_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ds4_conn_info"):
            self.lbl_ds4_conn_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ds4_status"):
            self.lbl_ds4_status.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
        self._refresh_ds4_conn_badge_icon()
        if hasattr(self, "lbl_grip_body"):
            self.lbl_grip_body.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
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

    def _refresh_ds4_conn_badge_icon(self, kind: str | None = None, *, error: bool = False) -> None:
        """Updates the USB / Bluetooth connection icon next to the connected DS4 name."""
        if not hasattr(self, "lbl_ds4_conn_badge_icon"):
            return
        if kind is not None:
            self._ds4_conn_icon_kind = kind
        active_kind = getattr(self, "_ds4_conn_icon_kind", "usb")
        color_hex = PALETTE["status_err"] if error else PALETTE["ps_blue"]
        cache_key = (active_kind, color_hex)
        if getattr(self, "_ds4_conn_icon_cache_key", None) == cache_key:
            return
        self._ds4_conn_icon_cache_key = cache_key
        self.lbl_ds4_conn_badge_icon.setPixmap(_build_ds4_conn_icon(active_kind, color_hex, size=15))
        self.lbl_ds4_conn_badge_icon.setToolTip("Connected via USB" if active_kind == "usb" else "Connected via Bluetooth")
