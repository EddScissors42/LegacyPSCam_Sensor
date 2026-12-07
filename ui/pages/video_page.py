"""
Declarative Qt 6 Page 0 Builder: Video Settings.
Constructs the PlayStation 4 Camera, Standard Webcam, Phone Camera (Wi-Fi QR),
and Additional Display Options sections.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QFrame, QProgressBar, QSizePolicy
)

from ui.theme import PALETTE
from ui.widgets import SettingBlock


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
        status_ok = f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['status_ok']}; background: transparent; border: none;"

        for attr in ("lbl_pscam_conn_title", "lbl_webcam_conn_title"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(heading_14)
        if hasattr(self, "lbl_phone_cam_conn_title"):
            self.lbl_phone_cam_conn_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
        for attr in ("lbl_ps_title", "lbl_wc_title", "lbl_qr_hdr", "lbl_ph_title", "lbl_disp_title"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(heading_13)
        for attr in ("lbl_pscam_info", "lbl_webcam_info", "lbl_wc_sub", "lbl_phone_cam_info", "lbl_steps", "lbl_disp_sub"):
            if hasattr(self, attr):
                getattr(self, attr).setStyleSheet(body_muted)
        if hasattr(self, "lbl_net_help"):
            self.lbl_net_help.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10.5px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if hasattr(self, "lbl_qr_caption"):
            self.lbl_qr_caption.setStyleSheet(body_dim)
        if hasattr(self, "lbl_pscam_ready_info"):
            self.lbl_pscam_ready_info.setStyleSheet(status_ok)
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
        if hasattr(self, "lbl_phone_cam_url"):
            self.lbl_phone_cam_url.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; color: {PALETTE['ps_blue']}; "
                f"background-color: {PALETTE['ps_blue_tint']}; padding: 7px 11px; border-radius: 9px; border: 1px solid {PALETTE['spec_badge_border']};"
            )
        if hasattr(self, "phone_cam_troubleshoot_pill"):
            self.phone_cam_troubleshoot_pill.setStyleSheet(f"""
                QFrame#phoneTroubleshootPill {{
                    background-color: {PALETTE["bg_card_subtle"]};
                    border: 1px solid {PALETTE["border_subtle"]};
                    border-radius: 14px;
                }}
            """)
        if hasattr(self, "lbl_webcam_icon"):
            self.lbl_webcam_icon.setPixmap(self.pix_status_err)
        if hasattr(self, "lbl_phone_cam_icon"):
            self.lbl_phone_cam_icon.setPixmap(self.pix_status_warn)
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
        self.lbl_pscam_info = QLabel("Plug your camera into a USB 3.0 port using an AUX adapter.", self.pscam_status_card)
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

        # 1.2 Connected Options Card (compact so Display Options sits right underneath)
        self.pscam_card = QFrame(self.page_video)
        self.pscam_card.setProperty("class", "card")
        ps_conn_layout = QVBoxLayout(self.pscam_card)
        ps_conn_layout.setContentsMargins(16, 12, 16, 12)
        ps_conn_layout.setSpacing(3)

        self.lbl_ps_title = QLabel("PlayStation®Camera", self.pscam_card)
        ps_conn_layout.addWidget(self.lbl_ps_title)

        self.lbl_pscam_ready_info = QLabel("Connected and ready to dance at 60 FPS", self.pscam_card)
        self.lbl_pscam_ready_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['status_ok']}; background: transparent; border: none;"
        )
        ps_conn_layout.addWidget(self.lbl_pscam_ready_info)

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

        # 2.2 Connected Card
        self.webcam_card = QFrame(self.page_video)
        self.webcam_card.setProperty("class", "card")
        self.webcam_card.setMinimumHeight(280)
        web_conn_layout = QVBoxLayout(self.webcam_card)
        web_conn_layout.setContentsMargins(16, 14, 16, 14)
        web_conn_layout.setSpacing(10)

        self.lbl_wc_title = QLabel("Webcam", self.webcam_card)
        web_conn_layout.addWidget(self.lbl_wc_title)

        self.lbl_wc_sub = QLabel("Choose your camera, picture quality, and capture speed.", self.webcam_card)
        web_conn_layout.addWidget(self.lbl_wc_sub)

        # 1. Row 1: Camera Device (Full width block)
        block_dev = SettingBlock(
            "Camera",
            "Active video source",
            object_name="settingBlockDev",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=90,
            parent=self.webcam_card,
        )
        dev_layout = block_dev.content_layout

        dev_ctrl_row = QHBoxLayout()
        dev_ctrl_row.setContentsMargins(0, 0, 0, 0)
        dev_ctrl_row.setSpacing(6)

        self.cb_cameras = QComboBox(block_dev)
        self.cb_cameras.setFixedHeight(32)
        self.cb_cameras.currentIndexChanged.connect(self._on_camera_selected)
        dev_ctrl_row.addWidget(self.cb_cameras, stretch=1)

        self.btn_refresh = self._create_reload_button(
            block_dev,
            "Scan / Refresh connected webcams",
            self._refresh_cameras,
        )
        dev_ctrl_row.addWidget(self.btn_refresh)
        dev_layout.addLayout(dev_ctrl_row)

        web_conn_layout.addWidget(block_dev)

        # 2. Row 2: Resolution & FPS side-by-side blocks below Camera Device
        row_res_fps = QHBoxLayout()
        row_res_fps.setSpacing(10)

        # Block 2: Resolution
        block_res = SettingBlock(
            "Resolution",
            "Higher quality looks sharper in the preview, while 640x480 keeps your PC cool and fast.",
            object_name="settingBlockRes",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.webcam_card,
        )
        res_layout = block_res.content_layout

        self.cb_res = QComboBox(block_res)
        self.cb_res.setFixedHeight(32)
        self.cb_res.addItems(["640x480 (Recommended)", "1280x720", "1920x1080"])
        self.cb_res.currentIndexChanged.connect(self._on_webcam_res_or_fps_changed)
        res_layout.addWidget(self.cb_res)
        row_res_fps.addWidget(block_res, stretch=1)

        # Block 3: FPS
        block_fps = SettingBlock(
            "Framerate",
            "30 FPS works great on most webcams; pick 60 FPS if your camera supports it.",
            object_name="settingBlockFps",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.webcam_card,
        )
        fps_layout = block_fps.content_layout

        self.cb_fps = QComboBox(block_fps)
        self.cb_fps.setFixedHeight(32)
        self.cb_fps.addItems(["30 FPS (Recommended)", "60 FPS"])
        self.cb_fps.currentIndexChanged.connect(self._on_webcam_res_or_fps_changed)
        fps_layout.addWidget(self.cb_fps)
        row_res_fps.addWidget(block_fps, stretch=1)

        web_conn_layout.addLayout(row_res_fps)

        # Backward compatibility handle for cb_preset
        self.cb_preset = QComboBox(self.webcam_card)
        self.cb_preset.setVisible(False)
        self.cb_preset.currentIndexChanged.connect(self._on_preset_selected)

        layout.addWidget(self.webcam_card)

    def _build_phone_cam_section(self, layout: QVBoxLayout):
        """Constructs Phone Camera (Wi-Fi WebApp QR Code) disconnected & connected views."""
        # 2.5.1 Disconnected View (Compact Status Header + Clean Two-Column QR Pairing Card)
        self.phone_cam_disconnected_box = QWidget(self.page_video)
        ph_disc_layout = QVBoxLayout(self.phone_cam_disconnected_box)
        ph_disc_layout.setContentsMargins(0, 0, 0, 0)
        ph_disc_layout.setSpacing(10)

        self.phone_cam_status_card = QFrame(self.phone_cam_disconnected_box)
        self.phone_cam_status_card.setProperty("class", "status_balloon")
        ph_bal_layout = QHBoxLayout(self.phone_cam_status_card)
        ph_bal_layout.setContentsMargins(16, 12, 16, 12)
        ph_bal_layout.setSpacing(12)

        self.lbl_phone_cam_icon = QLabel(self.phone_cam_status_card)
        self.lbl_phone_cam_icon.setPixmap(self.pix_status_warn)
        self.lbl_phone_cam_icon.setFixedSize(34, 34)
        self.lbl_phone_cam_icon.setScaledContents(True)
        self.lbl_phone_cam_icon.setStyleSheet("background: transparent; border: none;")
        ph_bal_layout.addWidget(self.lbl_phone_cam_icon)

        ph_text_col = QVBoxLayout()
        ph_text_col.setSpacing(1)
        self.lbl_phone_cam_conn_title = QLabel("Waiting for Phone Camera", self.phone_cam_status_card)
        self.lbl_phone_cam_conn_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 13.5px; font-weight: 600; color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_phone_cam_info = QLabel("Connect your iPhone or Android on the same Wi-Fi — no app install needed.", self.phone_cam_status_card)
        self.lbl_phone_cam_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        ph_text_col.addWidget(self.lbl_phone_cam_conn_title)
        ph_text_col.addWidget(self.lbl_phone_cam_info)
        ph_bal_layout.addLayout(ph_text_col, stretch=1)
        ph_disc_layout.addWidget(self.phone_cam_status_card)

        # Clean Two-Zone QR Pairing Card
        self.phone_cam_qr_card = QFrame(self.phone_cam_disconnected_box)
        self.phone_cam_qr_card.setProperty("class", "card")
        qr_card_layout = QVBoxLayout(self.phone_cam_qr_card)
        qr_card_layout.setContentsMargins(18, 16, 18, 14)
        qr_card_layout.setSpacing(14)

        qr_row = QHBoxLayout()
        qr_row.setSpacing(18)

        # Left column: QR Code inside crisp framed card + subtle caption
        qr_left_col = QVBoxLayout()
        qr_left_col.setSpacing(6)
        qr_left_col.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.qr_frame_box = QFrame(self.phone_cam_qr_card)
        self.qr_frame_box.setFixedSize(168, 168)
        self.qr_frame_box.setStyleSheet(f"""
            QFrame {{
                background-color: #FFFFFF;
                border: 1px solid {PALETTE["border_subtle"]};
                border-radius: 14px;
            }}
        """)
        qr_box_layout = QVBoxLayout(self.qr_frame_box)
        qr_box_layout.setContentsMargins(8, 8, 8, 8)
        qr_box_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_phone_qr_img = QLabel(self.qr_frame_box)
        self.lbl_phone_qr_img.setFixedSize(150, 150)
        self.lbl_phone_qr_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_phone_qr_img.setStyleSheet("background: transparent; border: none;")
        qr_box_layout.addWidget(self.lbl_phone_qr_img)
        qr_left_col.addWidget(self.qr_frame_box)

        self.lbl_qr_caption = QLabel("Scan with your phone", self.phone_cam_qr_card)
        self.lbl_qr_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        qr_left_col.addWidget(self.lbl_qr_caption)
        qr_row.addLayout(qr_left_col)

        # Right column: Clear numbered steps + Direct link bar
        instr_col = QVBoxLayout()
        instr_col.setSpacing(10)

        self.lbl_qr_hdr = QLabel("How to Connect", self.phone_cam_qr_card)
        instr_col.addWidget(self.lbl_qr_hdr)

        self.lbl_steps = QLabel(
            "<div style='line-height: 145%;'>"
            "<b>1. Same Wi-Fi</b> — Join the same network as this PC.<br>"
            "<b>2. Scan QR Code</b> — Point your phone camera here or open the link below.<br>"
            "<b>3. Allow Camera</b> — Tap <b>Advanced → Proceed</b> if prompted, then grant camera access."
            "</div>",
            self.phone_cam_qr_card
        )
        self.lbl_steps.setWordWrap(True)
        instr_col.addWidget(self.lbl_steps)
        instr_col.addStretch()

        url_bar = QHBoxLayout()
        url_bar.setSpacing(6)

        self.lbl_phone_cam_url = QLabel("https://127.0.0.1:8443", self.phone_cam_qr_card)
        self.lbl_phone_cam_url.setMinimumWidth(0)
        self.lbl_phone_cam_url.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_phone_cam_url.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_phone_cam_url.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; color: {PALETTE['ps_blue']}; "
            f"background-color: {PALETTE['ps_blue_tint']}; padding: 7px 11px; border-radius: 9px; border: 1px solid #D7E7FF;"
        )
        url_bar.addWidget(self.lbl_phone_cam_url, stretch=1)

        self.btn_refresh_phone_qr = self._create_reload_button(
            self.phone_cam_qr_card,
            "Refresh link and QR Code",
            lambda: self._refresh_phone_cam_qr(rotate_token=True),
        )
        url_bar.addWidget(self.btn_refresh_phone_qr)

        instr_col.addLayout(url_bar)
        qr_row.addLayout(instr_col, stretch=1)
        qr_card_layout.addLayout(qr_row)

        # Troubleshooting pill (mini explanation + Wi-Fi adapter & Firewall controls)
        self.phone_cam_troubleshoot_pill = QFrame(self.phone_cam_qr_card)
        self.phone_cam_troubleshoot_pill.setObjectName("phoneTroubleshootPill")
        pill_layout = QVBoxLayout(self.phone_cam_troubleshoot_pill)
        pill_layout.setContentsMargins(14, 10, 14, 10)
        pill_layout.setSpacing(8)

        self.lbl_net_help = QLabel(
            "<b>Can't connect?</b> Switch your PC's Wi-Fi adapter or allow Windows Firewall if the page won't open.",
            self.phone_cam_troubleshoot_pill,
        )
        self.lbl_net_help.setWordWrap(True)
        pill_layout.addWidget(self.lbl_net_help)

        net_bar = QHBoxLayout()
        net_bar.setSpacing(8)

        self.cb_phone_cam_ip = QComboBox(self.phone_cam_troubleshoot_pill)
        self.cb_phone_cam_ip.setFixedHeight(30)
        self.cb_phone_cam_ip.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_phone_cam_ip.setMinimumContentsLength(14)
        self.cb_phone_cam_ip.setMinimumWidth(140)
        self.cb_phone_cam_ip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.cb_phone_cam_ip.view().setMinimumWidth(280)
        self.cb_phone_cam_ip.setToolTip("Pick your PC's Wi-Fi or Ethernet address if your phone can't reach it")
        self.cb_phone_cam_ip.currentIndexChanged.connect(self._on_phone_cam_ip_changed)
        net_bar.addWidget(self.cb_phone_cam_ip, stretch=1)

        self.btn_phone_firewall = QPushButton("Allow Firewall", self.phone_cam_troubleshoot_pill)
        self.btn_phone_firewall.setProperty("class", "btn_secondary")
        self.btn_phone_firewall.setFixedHeight(30)
        self.btn_phone_firewall.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_phone_firewall.setToolTip(
            "Allow Phone Camera through Windows Firewall if the page won't open on your phone"
        )
        self.btn_phone_firewall.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_phone_firewall.clicked.connect(self._on_allow_phone_cam_firewall)
        net_bar.addWidget(self.btn_phone_firewall)

        pill_layout.addLayout(net_bar)
        qr_card_layout.addWidget(self.phone_cam_troubleshoot_pill)

        ph_disc_layout.addWidget(self.phone_cam_qr_card)
        layout.addWidget(self.phone_cam_disconnected_box)

        # 2.5.2 Connected Card (Shown when smartphone connects; QR Code disappears)
        self.phone_cam_card = QFrame(self.page_video)
        self.phone_cam_card.setProperty("class", "card")
        self.phone_cam_card.setMinimumHeight(280)
        ph_conn_layout = QVBoxLayout(self.phone_cam_card)
        ph_conn_layout.setContentsMargins(16, 14, 16, 14)
        ph_conn_layout.setSpacing(10)

        self.lbl_ph_title = QLabel("Phone Camera", self.phone_cam_card)
        ph_conn_layout.addWidget(self.lbl_ph_title)

        # Row 1: Connected Smartphone Info (Pulled to the top)
        block_ph_dev = SettingBlock(
            "Connected Phone",
            object_name="settingBlockPhoneDev",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=64,
            parent=self.phone_cam_card,
        )
        ph_dev_layout = block_ph_dev.content_layout

        self.lbl_phone_cam_ready_info = QLabel("Phone connected and ready over Wi-Fi", block_ph_dev)
        self.lbl_phone_cam_ready_info.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; font-weight: 600; color: {PALETTE['status_ok']}; background: transparent; border: none;"
        )
        ph_dev_layout.addWidget(self.lbl_phone_cam_ready_info)
        self.lbl_phone_device_meta = self.lbl_phone_cam_ready_info
        ph_conn_layout.addWidget(block_ph_dev)

        # Row 2: Resolution & FPS side-by-side blocks
        row_ph_res_fps = QHBoxLayout()
        row_ph_res_fps.setSpacing(10)

        block_ph_res = SettingBlock(
            "Resolution",
            "640x480 gives the fastest response over Wi-Fi.",
            object_name="settingBlockPhoneRes",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.phone_cam_card,
        )
        ph_res_layout = block_ph_res.content_layout

        self.cb_phone_res = QComboBox(block_ph_res)
        self.cb_phone_res.setFixedHeight(32)
        self.cb_phone_res.addItems(["640x480 (Recommended)", "1280x720"])
        self.cb_phone_res.currentIndexChanged.connect(self._on_phone_cam_settings_changed)
        ph_res_layout.addWidget(self.cb_phone_res)
        row_ph_res_fps.addWidget(block_ph_res, stretch=1)

        block_ph_fps = SettingBlock(
            "Framerate",
            "30 FPS is steady on any Wi-Fi; 60 FPS works best on fast 5 GHz Wi-Fi.",
            object_name="settingBlockPhoneFps",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=108,
            parent=self.phone_cam_card,
        )
        ph_fps_layout = block_ph_fps.content_layout

        self.cb_phone_fps = QComboBox(block_ph_fps)
        self.cb_phone_fps.setFixedHeight(32)
        self.cb_phone_fps.addItems(["30 FPS (Recommended)", "60 FPS"])
        self.cb_phone_fps.currentIndexChanged.connect(self._on_phone_cam_settings_changed)
        ph_fps_layout.addWidget(self.cb_phone_fps)
        row_ph_res_fps.addWidget(block_ph_fps, stretch=1)

        ph_conn_layout.addLayout(row_ph_res_fps)
        layout.addWidget(self.phone_cam_card)

    def _build_display_options_section(self, layout: QVBoxLayout):
        """Constructs Additional Display Options card (shown ONLY when connected)."""
        self.display_card = QFrame(self.page_video)
        self.display_card.setProperty("class", "card")
        self.display_card.setMinimumHeight(195)
        disp_layout = QVBoxLayout(self.display_card)
        disp_layout.setContentsMargins(16, 14, 16, 14)
        disp_layout.setSpacing(10)

        self.lbl_disp_title = QLabel("Display Options", self.display_card)
        disp_layout.addWidget(self.lbl_disp_title)

        self.lbl_disp_sub = QLabel("Adjust camera rotation and what appears in the preview window.", self.display_card)
        disp_layout.addWidget(self.lbl_disp_sub)

        # Block: Camera Orientation
        block_orient = SettingBlock(
            "Camera Rotation",
            "Rotate the picture if your camera is mounted sideways or upside down.",
            object_name="settingBlockOrient",
            font_heading=self.font_heading,
            font_body=self.font_body,
            min_height=92,
            parent=self.display_card,
        )
        orient_layout = block_orient.content_layout

        self.cb_orient = QComboBox(block_orient)
        self.cb_orient.setFixedHeight(32)
        self.cb_orient.addItems(["0° (Default)", "90° (Clockwise)", "180° (Inverted)", "270° (Counter-clockwise)"])
        curr_orient = self.cfg.get("camera_orientation", 0)
        orient_map = {0: 0, 90: 1, 180: 2, 270: 3}
        self.cb_orient.setCurrentIndex(orient_map.get(curr_orient, 0))
        self.cb_orient.currentIndexChanged.connect(self._on_orientation_changed)
        orient_layout.addWidget(self.cb_orient)

        disp_layout.addWidget(block_orient)

        self.chk_hud = QCheckBox("Show on-screen status and shortcuts in the tracking window", self.display_card)
        self.chk_hud.setChecked(self.cfg.get("show_hud", True))
        self.chk_hud.stateChanged.connect(self._on_display_options_changed)
        disp_layout.addWidget(self.chk_hud)

        layout.addWidget(self.display_card)
