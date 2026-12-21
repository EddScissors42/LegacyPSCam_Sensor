"""
Declarative Qt 6 Page 0 Builder: Video Settings.
Constructs the PlayStation 4 Camera, Standard Webcam, Phone Camera (Wi-Fi QR),
and Additional Display Options sections.
"""
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QFrame, QProgressBar, QSizePolicy
)

from ui.theme import PALETTE
from ui.widgets import (
    CardSectionHeader, SettingRow, SegmentedControl, SyncedHiddenCombo, ToggleSwitch
)


class UIVideoPageMixin:
    """Declarative builder for Page 0 (Video Settings)."""

    def _build_video_view(self):
        """Constructs Page 0: Video Settings."""
        self.page_video = QWidget()
        layout = QVBoxLayout(self.page_video)
        layout.setContentsMargins(0, 4, 6, 0)
        layout.setSpacing(12)

        self._build_pscam_section(layout)
        self._build_webcam_section(layout)
        self._build_phone_cam_section(layout)
        self._build_display_options_section(layout)

        layout.addStretch()

        self.scroll_video = self._create_scroll_page(self.page_video)
        self.stacked_view.addWidget(self.scroll_video)
        self._refresh_video_page_theme()

    def _refresh_video_page_theme(self) -> None:
        """Refreshes inline colors and icons on the Video Settings page from PALETTE."""
        heading_13 = f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
        heading_14 = f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        body_muted = f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        body_dim = f"font-family: '{self.font_body}'; font-size: 10px; color: {PALETTE['text_dim']}; background: transparent; border: none;"

        for attr in ("lbl_pscam_conn_title", "lbl_webcam_conn_title"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(heading_14)
        if hasattr(self, "lbl_qr_hdr"):
            self.lbl_qr_hdr.setStyleSheet(heading_13)
        for attr in ("lbl_pscam_info", "lbl_webcam_info", "lbl_steps"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(body_muted)
        if hasattr(self, "lbl_net_help"):
            self.lbl_net_help.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_qr_caption"):
            self.lbl_qr_caption.setStyleSheet(body_dim)
        if hasattr(self, "lbl_phone_cam_ready_info"):
            self.lbl_phone_cam_ready_info.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_ok']}; background: transparent; border: none;"
            )
        # Keep QR frame strictly white so phone cameras scan reliably in both Light & Dark Mode
        if hasattr(self, "qr_frame_box"):
            self.qr_frame_box.setStyleSheet(f"""
                QFrame {{
                    background-color: #FFFFFF;
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 14px;
                }}
            """)
        if hasattr(self, "phone_cam_net_divider"):
            self.phone_cam_net_divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")
        if hasattr(self, "webapp_legacy_notice_box"):
            self.webapp_legacy_notice_box.setStyleSheet(f"""
                QFrame#webappLegacyNoticeBox {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 12px;
                }}
            """)
        if hasattr(self, "lbl_webapp_legacy_title"):
            self.lbl_webapp_legacy_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 700; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_webapp_legacy_desc"):
            self.lbl_webapp_legacy_desc.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "btn_refresh_phone_qr"):
            self.btn_refresh_phone_qr.setIcon(getattr(self, "icon_reload", QIcon()))
        if hasattr(self, "lbl_webcam_icon"):
            self.lbl_webcam_icon.setPixmap(self.pix_status_err)
        if hasattr(self, "ps4_driver_progress_box"):
            self.ps4_driver_progress_box.setStyleSheet(f"""
                QFrame#ps4DriverProgressBox {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 12px;
                }}
            """)
        if hasattr(self, "ps4_driver_progress_bar"):
            pct = self.ps4_driver_progress_bar.value()
            bar_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
            self.ps4_driver_progress_bar.setStyleSheet(f"""
                QProgressBar {{
                    background-color: {PALETTE["border_subtle"]};
                    border: none;
                    border-radius: 3px;
                }}
                QProgressBar::chunk {{
                    background-color: {bar_color};
                    border-radius: 3px;
                }}
            """)
        if hasattr(self, "lbl_ps4_driver_step"):
            self.lbl_ps4_driver_step.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_ps4_driver_pct"):
            pct = self.ps4_driver_progress_bar.value() if hasattr(self, "ps4_driver_progress_bar") else 0
            pct_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
            self.lbl_ps4_driver_pct.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {pct_color}; background: transparent; border: none;"
            )
        for row_widget in getattr(self, "_video_setting_rows", []):
            row_widget.refresh_theme()
        for ctrl_widget in getattr(self, "_video_modern_controls", []):
            ctrl_widget.refresh_theme()

    def _build_pscam_section(self, layout: QVBoxLayout):
        """Constructs PlayStation 4 Camera disconnected balloon & connected options card."""
        # 1.1 Disconnected Balloon (Shown as the ONLY element when disconnected)
        self.pscam_disconnected_box = QWidget(self.page_video)
        ps_disc_layout = QVBoxLayout(self.pscam_disconnected_box)
        ps_disc_layout.setContentsMargins(0, 0, 0, 0)
        ps_disc_layout.setSpacing(10)

        self.pscam_status_card = QFrame(self.pscam_disconnected_box)
        self.pscam_status_card.setProperty("class", "status_balloon")
        card_layout = QHBoxLayout(self.pscam_status_card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(14)

        self.lbl_pscam_icon = QLabel(self.pscam_status_card)
        self.lbl_pscam_icon.setPixmap(self.pix_status_err)
        self.lbl_pscam_icon.setFixedSize(38, 38)
        self.lbl_pscam_icon.setStyleSheet("background: transparent; border: none;")
        card_layout.addWidget(self.lbl_pscam_icon)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.lbl_pscam_conn_title = QLabel("PlayStation Camera not connected", self.pscam_status_card)
        self.lbl_pscam_conn_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_pscam_info = QLabel("Connect to a USB 3.0 port using an AUX adapter.", self.pscam_status_card)
        self.lbl_pscam_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        text_col.addWidget(self.lbl_pscam_conn_title)
        text_col.addWidget(self.lbl_pscam_info)
        card_layout.addLayout(text_col, stretch=1)
        ps_disc_layout.addWidget(self.pscam_status_card)

        # Native 1-Click PS4 Camera WinUSB Driver Install/Repair action button
        self.btn_install_ps4_driver = QPushButton("Install PlayStation Camera Driver", self.pscam_disconnected_box)
        self.btn_install_ps4_driver.setProperty("class", "btn_balloon_action")
        self.btn_install_ps4_driver.setFixedHeight(42)
        self.btn_install_ps4_driver.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_install_ps4_driver.clicked.connect(self._install_ps4_driver_async)
        self.btn_install_ps4_driver.setVisible(False)
        ps_disc_layout.addWidget(self.btn_install_ps4_driver)
        self.btn_launch_pscam = self.btn_install_ps4_driver

        # Clean driver installation progress indicator (thin bar + last completed step + % underneath)
        self.ps4_driver_progress_box = QFrame(self.pscam_disconnected_box)
        self.ps4_driver_progress_box.setObjectName("ps4DriverProgressBox")
        self.ps4_driver_progress_box.setStyleSheet(f"""
            QFrame#ps4DriverProgressBox {{
                background-color: {PALETTE["bg_card_subtle"]};
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 12px;
            }}
        """)
        prog_layout = QVBoxLayout(self.ps4_driver_progress_box)
        prog_layout.setContentsMargins(14, 10, 14, 10)
        prog_layout.setSpacing(6)

        self.ps4_driver_progress_bar = QProgressBar(self.ps4_driver_progress_box)
        self.ps4_driver_progress_bar.setRange(0, 100)
        self.ps4_driver_progress_bar.setValue(0)
        self.ps4_driver_progress_bar.setTextVisible(False)
        self.ps4_driver_progress_bar.setFixedHeight(6)
        self.ps4_driver_progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {PALETTE["border_subtle"]};
                border: none;
                border-radius: 3px;
            }}
            QProgressBar::chunk {{
                background-color: {PALETTE["ps_blue"]};
                border-radius: 3px;
            }}
        """)
        prog_layout.addWidget(self.ps4_driver_progress_bar)

        prog_meta_row = QHBoxLayout()
        prog_meta_row.setContentsMargins(0, 0, 0, 0)
        prog_meta_row.setSpacing(8)

        self.lbl_ps4_driver_step = QLabel("Preparing WinUSB driver installation...", self.ps4_driver_progress_box)
        self.lbl_ps4_driver_step.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_ps4_driver_pct = QLabel("0%", self.ps4_driver_progress_box)
        self.lbl_ps4_driver_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_ps4_driver_pct.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        prog_meta_row.addWidget(self.lbl_ps4_driver_step, stretch=1)
        prog_meta_row.addWidget(self.lbl_ps4_driver_pct)
        prog_layout.addLayout(prog_meta_row)

        self.ps4_driver_progress_box.setVisible(False)
        ps_disc_layout.addWidget(self.ps4_driver_progress_box)
        layout.addWidget(self.pscam_disconnected_box)

        # 1.2 Connected Card (clean highlighted header band — simply "Connected")
        self._video_modern_controls = getattr(self, "_video_modern_controls", [])
        self.pscam_card = QFrame(self.page_video)
        self.pscam_card.setProperty("class", "card")
        ps_conn_layout = QVBoxLayout(self.pscam_card)
        ps_conn_layout.setContentsMargins(0, 0, 0, 0)
        ps_conn_layout.setSpacing(0)

        hdr_ps = CardSectionHeader(
            "PlayStation®Camera",
            "Connected",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            subtitle_color_token="status_ok",
            subtitle_bold=True,
            parent=self.pscam_card,
        )
        self.lbl_ps_title = hdr_ps.lbl_title
        self.lbl_pscam_ready_info = hdr_ps.lbl_subtitle
        self._video_modern_controls.append(hdr_ps)
        ps_conn_layout.addWidget(hdr_ps)

        layout.addWidget(self.pscam_card)

    def _build_webcam_section(self, layout: QVBoxLayout):
        """Constructs Standard Webcam disconnected balloon & connected settings card."""
        # 2.1 Disconnected Balloon
        self.webcam_disconnected_box = QWidget(self.page_video)
        web_disc_layout = QVBoxLayout(self.webcam_disconnected_box)
        web_disc_layout.setContentsMargins(0, 0, 0, 0)
        web_disc_layout.setSpacing(10)

        self.webcam_status_card = QFrame(self.webcam_disconnected_box)
        self.webcam_status_card.setProperty("class", "status_balloon")
        web_card_layout = QHBoxLayout(self.webcam_status_card)
        web_card_layout.setContentsMargins(16, 14, 16, 14)
        web_card_layout.setSpacing(14)

        self.lbl_webcam_icon = QLabel(self.webcam_status_card)
        self.lbl_webcam_icon.setPixmap(self.pix_status_err)
        self.lbl_webcam_icon.setFixedSize(38, 38)
        self.lbl_webcam_icon.setStyleSheet("background: transparent; border: none;")
        web_card_layout.addWidget(self.lbl_webcam_icon)

        web_text_col = QVBoxLayout()
        web_text_col.setSpacing(2)
        self.lbl_webcam_conn_title = QLabel("Webcam not connected", self.webcam_status_card)
        self.lbl_webcam_conn_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_webcam_info = QLabel("Plug in a USB webcam or enable your built-in camera.", self.webcam_status_card)
        self.lbl_webcam_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        web_text_col.addWidget(self.lbl_webcam_conn_title)
        web_text_col.addWidget(self.lbl_webcam_info)
        web_card_layout.addLayout(web_text_col, stretch=1)
        web_disc_layout.addWidget(self.webcam_status_card)

        self.btn_refresh_webcam = QPushButton("Search for Webcams", self.webcam_disconnected_box)
        self.btn_refresh_webcam.setProperty("class", "btn_balloon_action")
        self.btn_refresh_webcam.setFixedHeight(42)
        self.btn_refresh_webcam.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_webcam.clicked.connect(self._refresh_cameras)
        web_disc_layout.addWidget(self.btn_refresh_webcam)
        layout.addWidget(self.webcam_disconnected_box)

        # 2.2 Connected Card — Modern Grouped Settings Design (no nested boxes)
        self._video_setting_rows = getattr(self, "_video_setting_rows", [])
        self._video_modern_controls = getattr(self, "_video_modern_controls", [])

        self.webcam_card = QFrame(self.page_video)
        self.webcam_card.setProperty("class", "card")
        web_conn_layout = QVBoxLayout(self.webcam_card)
        web_conn_layout.setContentsMargins(0, 0, 0, 4)
        web_conn_layout.setSpacing(0)

        # Highlighted Section Header Band
        hdr_wc = CardSectionHeader(
            "Webcam",
            "Camera source, resolution, and capture speed",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.webcam_card,
        )
        self.lbl_wc_title = hdr_wc.lbl_title
        self.lbl_wc_sub = hdr_wc.lbl_subtitle
        self._video_modern_controls.append(hdr_wc)
        web_conn_layout.addWidget(hdr_wc)

        # Row 1: Active Camera Device
        row_dev = SettingRow(
            "Camera",
            "Active video source",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.webcam_card,
        )
        self.cb_cameras = QComboBox(row_dev)
        self.cb_cameras.setFixedHeight(32)
        self.cb_cameras.setMinimumWidth(195)
        self.cb_cameras.setMaximumWidth(260)
        self.cb_cameras.currentIndexChanged.connect(self._on_camera_selected)
        row_dev.control_layout.addWidget(self.cb_cameras)

        self.btn_refresh = self._create_reload_button(
            row_dev,
            "Scan / Refresh connected webcams",
            self._refresh_cameras,
        )
        row_dev.control_layout.addWidget(self.btn_refresh)
        self._video_setting_rows.append(row_dev)
        web_conn_layout.addWidget(row_dev)

        # Row 2: Resolution (Segmented Pill synced with cb_res)
        row_res = SettingRow(
            "Resolution",
            "480p keeps tracking fastest and coolest",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.webcam_card,
        )
        self.seg_res = SegmentedControl(
            ["480p", "720p", "1080p"],
            tooltips=[
                "640×480 (Recommended) — Lowest latency and CPU usage",
                "1280×720 (HD) — Sharper preview",
                "1920×1080 (Full HD) — Maximum preview detail",
            ],
            font_heading=self.font_heading,
            parent=row_res,
        )
        self.cb_res = SyncedHiddenCombo(self.seg_res, parent=self.webcam_card)
        self.cb_res.addItems(["640x480 (Recommended)", "1280x720", "1920x1080"])
        self.cb_res.currentIndexChanged.connect(self._on_webcam_res_or_fps_changed)
        self.seg_res.indexChanged.connect(self.cb_res.setCurrentIndex)
        row_res.control_layout.addWidget(self.seg_res)
        self._video_setting_rows.append(row_res)
        self._video_modern_controls.append(self.seg_res)
        web_conn_layout.addWidget(row_res)

        # Row 3: Framerate (Segmented Pill synced with cb_fps)
        row_fps = SettingRow(
            "Framerate",
            "Pick 60 FPS if your webcam supports it",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.webcam_card,
        )
        self.seg_fps = SegmentedControl(
            ["30 FPS", "60 FPS"],
            tooltips=[
                "30 FPS (Recommended) — Works reliably on all webcams",
                "60 FPS — Ultra-smooth motion on 60 FPS webcams",
            ],
            font_heading=self.font_heading,
            parent=row_fps,
        )
        self.cb_fps = SyncedHiddenCombo(self.seg_fps, parent=self.webcam_card)
        self.cb_fps.addItems(["30 FPS (Recommended)", "60 FPS"])
        self.cb_fps.currentIndexChanged.connect(self._on_webcam_res_or_fps_changed)
        self.seg_fps.indexChanged.connect(self.cb_fps.setCurrentIndex)
        row_fps.control_layout.addWidget(self.seg_fps)
        self._video_setting_rows.append(row_fps)
        self._video_modern_controls.append(self.seg_fps)
        web_conn_layout.addWidget(row_fps)

        # Backward compatibility handle for cb_preset
        self.cb_preset = QComboBox(self.webcam_card)
        self.cb_preset.setVisible(False)
        self.cb_preset.currentIndexChanged.connect(self._on_preset_selected)

        layout.addWidget(self.webcam_card)

    def _build_phone_cam_section(self, layout: QVBoxLayout):
        """Constructs Phone Camera (Wi-Fi WebApp QR Code) disconnected & connected views."""
        self._video_setting_rows = getattr(self, "_video_setting_rows", [])
        self._video_modern_controls = getattr(self, "_video_modern_controls", [])

        # 2.5.1 Disconnected View (Unified QR Pairing Card — no URL clutter, no duplicate balloon)
        self.phone_cam_disconnected_box = QWidget(self.page_video)
        ph_disc_layout = QVBoxLayout(self.phone_cam_disconnected_box)
        ph_disc_layout.setContentsMargins(0, 0, 0, 0)
        ph_disc_layout.setSpacing(10)

        self.phone_cam_qr_card = QFrame(self.phone_cam_disconnected_box)
        self.phone_cam_qr_card.setProperty("class", "card")
        qr_card_layout = QVBoxLayout(self.phone_cam_qr_card)
        qr_card_layout.setContentsMargins(0, 0, 0, 6)
        qr_card_layout.setSpacing(0)

        hdr_ph_qr = CardSectionHeader(
            "Phone Camera",
            "Connect your iPhone or Android on the same Wi-Fi",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.phone_cam_qr_card,
        )
        self.lbl_phone_cam_conn_title = hdr_ph_qr.lbl_title
        self.lbl_phone_cam_info = hdr_ph_qr.lbl_subtitle
        self._video_modern_controls.append(hdr_ph_qr)
        qr_card_layout.addWidget(hdr_ph_qr)

        # QR + Concise Steps Zone
        qr_body = QWidget(self.phone_cam_qr_card)
        qr_row = QHBoxLayout(qr_body)
        qr_row.setContentsMargins(18, 16, 18, 14)
        qr_row.setSpacing(20)

        # Left column: Crisp QR Code frame + subtle caption
        qr_left_col = QVBoxLayout()
        qr_left_col.setSpacing(6)
        qr_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.qr_frame_box = QFrame(qr_body)
        self.qr_frame_box.setFixedSize(172, 172)
        qr_box_layout = QVBoxLayout(self.qr_frame_box)
        qr_box_layout.setContentsMargins(8, 8, 8, 8)
        qr_box_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_phone_qr_img = QLabel(self.qr_frame_box)
        self.lbl_phone_qr_img.setFixedSize(154, 154)
        self.lbl_phone_qr_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_phone_qr_img.setStyleSheet("background: transparent; border: none; color: #1E293B; font-size: 11px;")
        qr_box_layout.addWidget(self.lbl_phone_qr_img)
        qr_left_col.addWidget(self.qr_frame_box)

        self.lbl_qr_caption = QLabel("Scan with your phone", qr_body)
        self.lbl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_left_col.addWidget(self.lbl_qr_caption)
        qr_row.addLayout(qr_left_col)

        # Right column A: Short direct steps + Refresh QR button (shown before any player connects)
        self.phone_qr_instr_widget = QWidget(qr_body)
        self.phone_qr_instr_widget.setStyleSheet("background: transparent; border: none;")
        instr_col = QVBoxLayout(self.phone_qr_instr_widget)
        instr_col.setContentsMargins(0, 0, 0, 0)
        instr_col.setSpacing(10)

        self.lbl_qr_hdr = QLabel("How to Connect", self.phone_qr_instr_widget)
        instr_col.addWidget(self.lbl_qr_hdr)

        self.lbl_steps = QLabel(
            "<div style='line-height: 155%;'>"
            "<b>1.</b> Join the same Wi-Fi as this PC.<br>"
            "<b>2.</b> Scan the QR Code with your phone camera.<br>"
            "<b>3.</b> Tap <b>Advanced → Proceed</b> if asked, then allow Camera access."
            "</div>",
            self.phone_qr_instr_widget,
        )
        self.lbl_steps.setWordWrap(True)
        instr_col.addWidget(self.lbl_steps)
        instr_col.addStretch()

        qr_action_row = QHBoxLayout()
        qr_action_row.setSpacing(8)
        self.btn_refresh_phone_qr = QPushButton("  New QR Code", self.phone_qr_instr_widget)
        self.btn_refresh_phone_qr.setProperty("class", "btn_secondary")
        self.btn_refresh_phone_qr.setFixedHeight(32)
        self.btn_refresh_phone_qr.setIcon(getattr(self, "icon_reload", QIcon()))
        self.btn_refresh_phone_qr.setIconSize(QSize(13, 13))
        self.btn_refresh_phone_qr.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_phone_qr.setToolTip("Generate a fresh QR Code")
        self.btn_refresh_phone_qr.clicked.connect(lambda: self._refresh_phone_cam_qr(rotate_token=True))
        qr_action_row.addWidget(self.btn_refresh_phone_qr)
        qr_action_row.addStretch()
        instr_col.addLayout(qr_action_row)

        qr_row.addWidget(self.phone_qr_instr_widget, stretch=1)

        # Right column B: 6-Player Slots Grid (shown beside persistent QR Code in Unified Phone WebApp once 1+ player connects)
        self.webapp_slots_widget = QWidget(qr_body)
        self.webapp_slots_widget.setStyleSheet("background: transparent; border: none;")
        slots_grid = QGridLayout(self.webapp_slots_widget)
        slots_grid.setContentsMargins(0, 0, 0, 0)
        slots_grid.setHorizontalSpacing(8)
        slots_grid.setVerticalSpacing(8)

        self.webapp_slot_boxes = []
        self.webapp_slot_dots = []
        self.webapp_slot_titles = []
        self.webapp_slot_subs = []
        self.webapp_slot_remove_btns = []

        for idx in range(6):
            box = QFrame(self.webapp_slots_widget)
            box.setObjectName(f"webappSlot{idx}")
            box.setFixedHeight(54)
            bl = QHBoxLayout(box)
            bl.setContentsMargins(10, 6, 10, 6)
            bl.setSpacing(8)

            dot = QFrame(box)
            dot.setFixedSize(10, 10)
            bl.addWidget(dot, alignment=Qt.AlignmentFlag.AlignVCenter)

            tcol = QVBoxLayout()
            tcol.setContentsMargins(0, 0, 0, 0)
            tcol.setSpacing(1)
            lbl_t = QLabel(f"P{idx + 1}", box)
            lbl_s = QLabel("Empty", box)
            tcol.addWidget(lbl_t)
            tcol.addWidget(lbl_s)
            bl.addLayout(tcol, stretch=1)

            btn_rm = QPushButton("×", box)
            btn_rm.setFixedSize(22, 22)
            btn_rm.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_rm.setToolTip(f"Disconnect Player {idx + 1}")
            btn_rm.clicked.connect(lambda _checked=False, i=idx: self._on_disconnect_webapp_slot(i))
            btn_rm.setVisible(False)
            bl.addWidget(btn_rm)

            slots_grid.addWidget(box, idx // 2, idx % 2)
            self.webapp_slot_boxes.append(box)
            self.webapp_slot_dots.append(dot)
            self.webapp_slot_titles.append(lbl_t)
            self.webapp_slot_subs.append(lbl_s)
            self.webapp_slot_remove_btns.append(btn_rm)

        self.webapp_slots_widget.setVisible(False)
        qr_row.addWidget(self.webapp_slots_widget, stretch=1)
        qr_card_layout.addWidget(qr_body)

        # Clean hairline divider + integrated network troubleshooting strip
        net_div_wrap = QHBoxLayout()
        net_div_wrap.setContentsMargins(16, 0, 16, 0)
        self.phone_cam_net_divider = QFrame(self.phone_cam_qr_card)
        self.phone_cam_net_divider.setFixedHeight(1)
        net_div_wrap.addWidget(self.phone_cam_net_divider)
        qr_card_layout.addLayout(net_div_wrap)

        net_footer = QWidget(self.phone_cam_qr_card)
        net_footer_lay = QVBoxLayout(net_footer)
        net_footer_lay.setContentsMargins(16, 10, 16, 8)
        net_footer_lay.setSpacing(7)

        self.lbl_net_help = QLabel(
            "<b>Can't connect?</b> Switch network adapter or allow Windows Firewall.",
            net_footer,
        )
        self.lbl_net_help.setWordWrap(True)
        net_footer_lay.addWidget(self.lbl_net_help)

        net_bar = QHBoxLayout()
        net_bar.setSpacing(8)

        self.cb_phone_cam_ip = QComboBox(net_footer)
        self.cb_phone_cam_ip.setFixedHeight(30)
        self.cb_phone_cam_ip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_phone_cam_ip.setMinimumContentsLength(14)
        self.cb_phone_cam_ip.setMinimumWidth(140)
        self.cb_phone_cam_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cb_phone_cam_ip.view().setMinimumWidth(280)
        self.cb_phone_cam_ip.setToolTip("Select your PC's Wi-Fi or Ethernet address")
        self.cb_phone_cam_ip.currentIndexChanged.connect(self._on_phone_cam_ip_changed)
        net_bar.addWidget(self.cb_phone_cam_ip, stretch=1)

        self.btn_phone_firewall = QPushButton("Allow Firewall", net_footer)
        self.btn_phone_firewall.setProperty("class", "btn_secondary")
        self.btn_phone_firewall.setFixedHeight(30)
        self.btn_phone_firewall.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_phone_firewall.setToolTip("Allow Phone Camera through Windows Firewall")
        self.btn_phone_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_phone_firewall.clicked.connect(self._on_allow_phone_cam_firewall)
        net_bar.addWidget(self.btn_phone_firewall)

        net_footer_lay.addLayout(net_bar)
        qr_card_layout.addWidget(net_footer)

        ph_disc_layout.addWidget(self.phone_cam_qr_card)

        # Bottom Notice Banner (WebApp mode only): guides users who want classic Kinect-style Phone Camera / Controller
        self.webapp_legacy_notice_box = QFrame(self.phone_cam_disconnected_box)
        self.webapp_legacy_notice_box.setObjectName("webappLegacyNoticeBox")
        notice_lay = QHBoxLayout(self.webapp_legacy_notice_box)
        notice_lay.setContentsMargins(14, 10, 14, 10)
        notice_lay.setSpacing(12)

        notice_text_col = QVBoxLayout()
        notice_text_col.setContentsMargins(0, 0, 0, 0)
        notice_text_col.setSpacing(2)

        self.lbl_webapp_legacy_title = QLabel(
            "Want to use your phone camera as a full-body Kinect sensor?",
            self.webapp_legacy_notice_box,
        )
        self.lbl_webapp_legacy_title.setWordWrap(True)
        notice_text_col.addWidget(self.lbl_webapp_legacy_title)

        self.lbl_webapp_legacy_desc = QLabel(
            "You can re-enable the classic Phone Camera and Phone Controller menus anytime in Settings → General.",
            self.webapp_legacy_notice_box,
        )
        self.lbl_webapp_legacy_desc.setWordWrap(True)
        notice_text_col.addWidget(self.lbl_webapp_legacy_desc)
        notice_lay.addLayout(notice_text_col, stretch=1)

        self.btn_webapp_open_settings = QPushButton("Open Settings", self.webapp_legacy_notice_box)
        self.btn_webapp_open_settings.setProperty("class", "btn_secondary")
        self.btn_webapp_open_settings.setFixedHeight(30)
        self.btn_webapp_open_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_webapp_open_settings.clicked.connect(lambda: self._open_settings_page("general"))
        notice_lay.addWidget(self.btn_webapp_open_settings, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.webapp_legacy_notice_box.setVisible(bool(self.cfg.get("webapp_controller_enabled", True)))
        ph_disc_layout.addWidget(self.webapp_legacy_notice_box)
        layout.addWidget(self.phone_cam_disconnected_box)

        # 2.5.2 Connected Card — Modern Grouped Settings Design
        self.phone_cam_card = QFrame(self.page_video)
        self.phone_cam_card.setProperty("class", "card")
        ph_conn_layout = QVBoxLayout(self.phone_cam_card)
        ph_conn_layout.setContentsMargins(0, 0, 0, 4)
        ph_conn_layout.setSpacing(0)

        hdr_ph = CardSectionHeader(
            "Phone Camera",
            "Streaming over Wi-Fi",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.phone_cam_card,
        )
        self.lbl_ph_title = hdr_ph.lbl_title
        self._video_modern_controls.append(hdr_ph)
        ph_conn_layout.addWidget(hdr_ph)

        # Row 1: Connected Smartphone Status
        row_ph_dev = SettingRow(
            "Connected Phone",
            "Active wireless video source",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.phone_cam_card,
        )
        self.lbl_phone_cam_ready_info = QLabel("Connected", row_ph_dev)
        self.lbl_phone_device_meta = self.lbl_phone_cam_ready_info
        row_ph_dev.control_layout.addWidget(self.lbl_phone_cam_ready_info)
        self._video_setting_rows.append(row_ph_dev)
        ph_conn_layout.addWidget(row_ph_dev)

        # Row 2: Resolution (Segmented Pill synced with cb_phone_res)
        row_ph_res = SettingRow(
            "Resolution",
            "480p gives the lowest latency over Wi-Fi",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.phone_cam_card,
        )
        self.seg_phone_res = SegmentedControl(
            ["480p", "720p"],
            tooltips=[
                "640×480 (Recommended) — Fastest Wi-Fi response",
                "1280×720 (HD) — Sharper preview",
            ],
            font_heading=self.font_heading,
            parent=row_ph_res,
        )
        self.cb_phone_res = SyncedHiddenCombo(self.seg_phone_res, parent=self.phone_cam_card)
        self.cb_phone_res.addItems(["640x480 (Recommended)", "1280x720"])
        self.cb_phone_res.currentIndexChanged.connect(self._on_phone_cam_settings_changed)
        self.seg_phone_res.indexChanged.connect(self.cb_phone_res.setCurrentIndex)
        row_ph_res.control_layout.addWidget(self.seg_phone_res)
        self._video_setting_rows.append(row_ph_res)
        self._video_modern_controls.append(self.seg_phone_res)
        ph_conn_layout.addWidget(row_ph_res)

        # Row 3: Framerate (Segmented Pill synced with cb_phone_fps)
        row_ph_fps = SettingRow(
            "Framerate",
            "60 FPS works best on 5 GHz Wi-Fi",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.phone_cam_card,
        )
        self.seg_phone_fps = SegmentedControl(
            ["30 FPS", "60 FPS"],
            tooltips=[
                "30 FPS (Recommended) — Steady on any Wi-Fi",
                "60 FPS — Best on fast 5 GHz Wi-Fi",
            ],
            font_heading=self.font_heading,
            parent=row_ph_fps,
        )
        self.cb_phone_fps = SyncedHiddenCombo(self.seg_phone_fps, parent=self.phone_cam_card)
        self.cb_phone_fps.addItems(["30 FPS (Recommended)", "60 FPS"])
        self.cb_phone_fps.currentIndexChanged.connect(self._on_phone_cam_settings_changed)
        self.seg_phone_fps.indexChanged.connect(self.cb_phone_fps.setCurrentIndex)
        row_ph_fps.control_layout.addWidget(self.seg_phone_fps)
        self._video_setting_rows.append(row_ph_fps)
        self._video_modern_controls.append(self.seg_phone_fps)
        ph_conn_layout.addWidget(row_ph_fps)

        layout.addWidget(self.phone_cam_card)

    def _build_display_options_section(self, layout: QVBoxLayout):
        """Constructs Additional Display Options card (shown ONLY when connected)."""
        self._video_setting_rows = getattr(self, "_video_setting_rows", [])
        self._video_modern_controls = getattr(self, "_video_modern_controls", [])

        self.display_card = QFrame(self.page_video)
        self.display_card.setProperty("class", "card")
        disp_layout = QVBoxLayout(self.display_card)
        disp_layout.setContentsMargins(0, 0, 0, 4)
        disp_layout.setSpacing(0)

        # Highlighted Section Header Band
        hdr_disp = CardSectionHeader(
            "Display & Preview",
            "Preview orientation and fast-shutter exposure",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.display_card,
        )
        self.hdr_disp = hdr_disp
        self.lbl_disp_title = hdr_disp.lbl_title
        self.lbl_disp_sub = hdr_disp.lbl_subtitle
        self._video_modern_controls.append(hdr_disp)
        disp_layout.addWidget(hdr_disp)

        # Row 1: Camera Rotation (4-way Segmented Pill synced with cb_orient)
        row_orient = SettingRow(
            "Camera Rotation",
            "Rotate if your camera is mounted sideways or upside down",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.display_card,
        )
        self.row_orient = row_orient
        self.seg_orient = SegmentedControl(
            ["0°", "90°", "180°", "270°"],
            tooltips=[
                "0° (Default)",
                "90° (Clockwise)",
                "180° (Inverted)",
                "270° (Counter-clockwise)",
            ],
            font_heading=self.font_heading,
            parent=row_orient,
        )
        self.cb_orient = SyncedHiddenCombo(self.seg_orient, parent=self.display_card)
        self.cb_orient.addItems(["0° (Default)", "90° (Clockwise)", "180° (Inverted)", "270° (Counter-clockwise)"])
        curr_orient = self.cfg.get("camera_orientation", 0)
        orient_map = {0: 0, 90: 1, 180: 2, 270: 3}
        self.cb_orient.setCurrentIndex(orient_map.get(curr_orient, 0))
        self.cb_orient.currentIndexChanged.connect(self._on_orientation_changed)
        self.seg_orient.indexChanged.connect(self.cb_orient.setCurrentIndex)
        row_orient.control_layout.addWidget(self.seg_orient)
        self._video_setting_rows.append(row_orient)
        self._video_modern_controls.append(self.seg_orient)
        disp_layout.addWidget(row_orient)

        # Row 2: Anti-Motion-Blur Shutter Lock (Webcam / Phone Camera only; hidden for PlayStation Camera)
        row_shutter = SettingRow(
            "Anti-Motion-Blur",
            "Locks fast shutter speed to keep rapid hand swings sharp (disable if video looks too dark)",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.display_card,
        )
        self.row_shutter = row_shutter
        self.chk_anti_motion_blur = ToggleSwitch(parent=row_shutter)
        self.chk_anti_motion_blur.setChecked(bool(self.cfg.get("anti_motion_blur_enabled", True)))
        self.chk_anti_motion_blur.toggled.connect(self._on_anti_motion_blur_toggled)
        row_shutter.control_layout.addWidget(self.chk_anti_motion_blur)
        self._video_setting_rows.append(row_shutter)
        self._video_modern_controls.append(self.chk_anti_motion_blur)
        disp_layout.addWidget(row_shutter)

        layout.addWidget(self.display_card)
